//! Data recipes: build, generate, check and export a training dataset from a small versioned file.
//!
//! A recipe is a JSON document with blocks. Each block reads rows (an object) from its source or a
//! previous block, transforms them and writes rows onward. Rows travel as one line of JSON in a
//! stream, so a large dataset never sits in memory whole. A run writes its result rows to a
//! temporary file next to the final name and renames it only when the run finishes; a cancelled
//! or failed run leaves no file under the final name. Every row that the generation or a check
//! rejects is kept in a side file with its reason, never dropped silently.
//!
//! No block runs code from the recipe: templates are plain `{field}` substitutions, map values are
//! literals, and filter/check rules are expressions with a fixed set of functions (see [`evaluate`]).
//! [`plan`] lists every file, web address and provider a recipe touches before anything runs, so a
//! recipe from a stranger is safe to open and run only after that list has been read.
//!
//! Output rows are plain JSONL in the formats a training run reads ([`block Output`]). The `train`
//! package (`fllm-rs train`) reads ChatML `messages` rows and preference pairs; the chat, generic
//! text and eval files this module writes are documented in `docs/data-recipes.md`.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

/// The recipe format version this build reads. A recipe with a different version is refused.
pub const FORMAT_VERSION: u64 = 1;

/// All formats [`Output`] can write. `messages` is the training default (ChatML shape).
pub const OUTPUT_FORMATS: [&str; 9] = [
    "messages", "chatml", "alpaca", "sharegpt", "preference", "feedback", "text", "train", "eval",
];

/// Seed step for the per-row streams of a seeded run (SplitMix64 constants).
const STREAM_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// One validation problem, bound to the block that caused it.
#[derive(Debug, Clone)]
pub struct Issue {
    pub block: Option<String>,
    pub message: String,
}

impl Issue {
    fn block(block: &str, message: impl Into<String>) -> Self {
        Self { block: Some(block.to_owned()), message: message.into() }
    }
    fn whole(message: impl Into<String>) -> Self {
        Self { block: None, message: message.into() }
    }
    pub fn to_json(&self) -> Value {
        json!({"block": self.block, "message": self.message})
    }
}

/// What a check of a recipe found. `ok` is true only with no issues.
pub struct CheckReport {
    pub ok: bool,
    pub issues: Vec<Issue>,
    /// Every web address, provider and input file the recipe will use (read before running).
    pub external: Vec<String>,
    /// One line per block, for the readable chain in the pages.
    pub blocks: Vec<Value>,
}

impl CheckReport {
    pub fn to_json(&self) -> Value {
        json!({
            "ok": self.ok,
            "issues": self.issues.iter().map(Issue::to_json).collect::<Vec<_>>(),
            "external": self.external,
            "blocks": self.blocks,
        })
    }
}

/// The list a recipe from a stranger is judged by: its web addresses, providers and input files.
pub fn plan(recipe: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |s: String| {
        let s = s.trim().to_owned();
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    };
    let Some(blocks) = recipe.get("blocks").and_then(Value::as_array) else {
        return out;
    };
    for block in blocks {
        for (key, value) in block.as_object().map(|o| o.iter()).into_iter().flatten() {
            match key.as_str() {
                "url" | "path" | "dataset" | "provider" | "base_url" => {
                    if let Some(s) = value.as_str() {
                        push(format!("{key}: {s}"));
                    }
                }
                "urls" => {
                    if let Some(items) = value.as_array() {
                        for item in items {
                            if let Some(s) = item.as_str() {
                                push(format!("url: {s}"));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if block.get("kind").and_then(Value::as_str) == Some("web") {
            if let Some(s) = block.get("url").and_then(Value::as_str) {
                push(format!("url: {s}"));
            }
        }
        if block.get("kind").and_then(Value::as_str) == Some("hub") {
            if let Some(s) = block.get("dataset").and_then(Value::as_str) {
                push(format!("dataset: {s}"));
            }
        }
    }
    out
}

fn block_id(block: &Value, fallback: usize) -> String {
    block
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("block{}", fallback + 1))
}

fn str_field<'a>(block: &'a Value, key: &str) -> Option<&'a str> {
    block.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty())
}

/// Validates a recipe without running it: version, block kinds, references between blocks, and
/// every field each kind needs. Errors name the block that causes them.
pub fn check(recipe: &Value) -> CheckReport {
    let mut issues: Vec<Issue> = Vec::new();
    let external = plan(recipe);
    let version = recipe.get("version").and_then(Value::as_u64);
    if version != Some(FORMAT_VERSION) {
        issues.push(Issue::whole(format!(
            "unsupported recipe version {version:?}; this build reads version {FORMAT_VERSION}"
        )));
    }
    let Some(blocks) = recipe.get("blocks").and_then(Value::as_array) else {
        issues.push(Issue::whole("the recipe has no `blocks` array"));
        return CheckReport { ok: false, issues, external, blocks: Vec::new() };
    };
    if blocks.is_empty() {
        issues.push(Issue::whole("the recipe has no blocks"));
    }
    let mut ids: HashMap<String, usize> = HashMap::new();
    let mut seen_output = false;
    let mut summary: Vec<Value> = Vec::new();
    for (i, block) in blocks.iter().enumerate() {
        let id = block_id(block, i);
        if ids.insert(id.clone(), i).is_some() {
            issues.push(Issue::block(&id, "duplicate block id"));
        }
        let kind = block.get("kind").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
        let label = block
            .get("label")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| id.clone());
        summary.push(json!({"id": id, "kind": kind, "label": label}));
        check_block(block, &id, &kind, &ids, &mut issues, &mut seen_output);
    }
    // References must point to an earlier block (a cycle is an error, never a hang).
    for (i, block) in blocks.iter().enumerate() {
        let id = block_id(block, i);
        if let Some(from) = str_field(block, "from") {
            match ids.get(from) {
                Some(&pos) if pos < i => {}
                Some(_) => issues.push(Issue::block(&id, format!("block `{from}` does not come before this block"))),
                None => issues.push(Issue::block(&id, format!("unknown source block `{from}`"))),
            }
        }
    }
    let has_output = blocks.iter().any(|b| b.get("kind").and_then(Value::as_str) == Some("output"));
    if !has_output {
        issues.push(Issue::whole("the recipe has no output block; rows would go nowhere"));
    }
    CheckReport { ok: issues.is_empty(), issues, external, blocks: summary }
}

fn check_block(block: &Value, id: &str, kind: &str, ids: &HashMap<String, usize>, issues: &mut Vec<Issue>, seen_output: &mut bool) {
    let need = |key: &str, issues: &mut Vec<Issue>| {
        if str_field(block, key).is_none() {
            issues.push(Issue::block(id, format!("missing `{key}`")));
        }
    };
    match kind {
        "file" => {
            need("path", issues);
            let fmt = str_field(block, "format").unwrap_or("auto");
            if !["auto", "jsonl", "csv", "tsv", "parquet", "text", "document"].contains(&fmt) {
                issues.push(Issue::block(id, format!("unknown file format `{fmt}` (jsonl, csv, tsv, parquet, text, document, auto)")));
            }
        }
        "hub" => need("dataset", issues),
        "inline" | "rows" => {}
        "web" => {
            if str_field(block, "url").is_none() && block.get("urls").and_then(Value::as_array).is_none_or(|a| a.is_empty()) {
                issues.push(Issue::block(id, "missing `url` or `urls`"));
            }
        }
        "generate" | "score" => {
            if str_field(block, "prompt").is_none() && str_field(block, "template").is_none() {
                issues.push(Issue::block(id, "missing `prompt` (a template with {field} references)"));
            }
            let names_model = str_field(block, "provider").is_some()
                || str_field(block, "model").is_some()
                || block.get("provider").is_some_and(Value::is_null)
                || block.get("model").is_some_and(Value::is_null);
            if !names_model {
                issues.push(Issue::block(id, "missing `provider` or `model` (the local model when the recipe runs on a server)"));
            }
            if kind == "generate" {
                if let Some(mode) = str_field(block, "mode") {
                    if !["text", "structured"].contains(&mode) {
                        issues.push(Issue::block(id, format!("unknown generate mode `{mode}` (text, structured)")));
                    }
                }
                if block.get("schema").is_some() && block.get("schema").is_some_and(|s| !s.is_object()) {
                    issues.push(Issue::block(id, "`schema` must be a JSON schema object"));
                }
            }
        }
        "template" => {
            if block.get("fields").and_then(Value::as_object).is_none() {
                issues.push(Issue::block(id, "missing `fields` object (field name to template or literal)"));
            }
        }
        "filter" => {
            let has_where = block.get("where").and_then(Value::as_str).is_some();
            if !has_where && block.get("rules").and_then(Value::as_array).is_none() {
                issues.push(Issue::block(id, "missing `where` expression or `rules` array"));
            } else if block.get("rules").and_then(Value::as_array).is_some() {
                check_rules(block.get("rules").and_then(Value::as_array), id, issues);
            }
        }
        "check" => check_rules(block.get("rules").and_then(Value::as_array).or_else(|| block.get("checks").and_then(Value::as_array)), id, issues),
        "sample" => {
            if block.get("limit").and_then(Value::as_u64).is_none() && block.get("fraction").and_then(Value::as_f64).is_none() {
                issues.push(Issue::block(id, "missing `limit` or `fraction`"));
            }
        }
        "shuffle" => {}
        "split" => {
            if block.get("eval_fraction").and_then(Value::as_f64).is_none() && block.get("eval").and_then(Value::as_u64).is_none() {
                issues.push(Issue::block(id, "missing `eval_fraction` (0 to 1) or `eval` count"));
            }
        }
        "output" => {
            if *seen_output {
                issues.push(Issue::block(id, "a recipe has one output block"));
            }
            *seen_output = true;
            if let Some(fmt) = str_field(block, "format") {
                if !OUTPUT_FORMATS.contains(&fmt) {
                    issues.push(Issue::block(id, format!("unknown output format `{fmt}`")));
                }
            }
            if let Some(w) = block.get("max_tokens").and_then(Value::as_u64) {
                if w == 0 {
                    issues.push(Issue::block(id, "`max_tokens` must be above 0"));
                }
            }
        }
        "" => issues.push(Issue::block(id, "missing `kind`")),
        other => issues.push(Issue::block(id, format!("unknown block kind `{other}`"))),
    }
    let _ = ids;
}

fn check_rules(rules: Option<&Vec<Value>>, id: &str, issues: &mut Vec<Issue>) {
    let Some(rules) = rules else {
        issues.push(Issue::block(id, "missing `rules` array"));
        return;
    };
    for rule in rules {
        match rule.get("type").and_then(Value::as_str) {
            Some("regex") if str_field(rule, "pattern").is_none() && str_field(rule, "field").is_none() => {
                issues.push(Issue::block(id, "a regex rule needs `pattern` and `field`"));
            }
            Some("regex") => {
                if let Some(p) = str_field(rule, "pattern") {
                    if let Err(e) = regex::Regex::new(p) {
                        issues.push(Issue::block(id, format!("bad regular expression `{p}`: {e}")));
                    }
                }
            }
            Some("schema") if rule.get("schema").is_none_or(|s| !s.is_object()) => {
                issues.push(Issue::block(id, "a schema rule needs a `schema` object"));
            }
            Some("length") | Some("language") | Some("duplicate") | Some("score") | Some("expr") => {
                if rule.get("field").and_then(Value::as_str).is_none() && rule.get("type") == Some(&json!("expr")) && rule.get("expr").is_none() {
                    issues.push(Issue::block(id, "this rule needs a `field` (or an `expr` for type expr)"));
                }
            }
            Some(other) => issues.push(Issue::block(id, format!("unknown rule type `{other}`"))),
            None => issues.push(Issue::block(id, "a rule has no `type`")),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Expressions: a fixed set of comparisons and functions, never code from the recipe.
// ---------------------------------------------------------------------------------------------------------------

/// Evaluates one rule expression against a row. Grammar (nothing else is accepted):
/// `field`, `field op literal`, `func(arg, ...)`, `not expr`, `expr and expr`, `expr or expr`.
/// Literals: numbers, "strings", true, false, null. Functions: len, lower, upper, trim, contains,
/// starts_with, ends_with, is_number, is_string, is_array, is_object, has, abs, min, max, score.
/// An unknown function or a malformed expression is an error that names the expression.
pub fn evaluate(expr: &str, row: &Map<String, Value>) -> Result<Value, String> {
    let tokens = lex(expr)?;
    let mut pos = 0usize;
    let value = parse_or(&tokens, &mut pos, row, expr)?;
    if pos != tokens.len() {
        return Err(format!("the expression `{expr}` has trailing text"));
    }
    Ok(value)
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    Op(&'static str),
    LParen,
    RParen,
    Comma,
}

fn lex(expr: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            '"' | '\'' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        s.push(chars[i + 1]);
                        i += 2;
                    } else if chars[i] == quote {
                        closed = true;
                        i += 1;
                        break;
                    } else {
                        s.push(chars[i]);
                        i += 1;
                    }
                }
                if !closed {
                    return Err(format!("unterminated string in expression `{expr}`"));
                }
                out.push(Tok::Str(s));
            }
            '=' | '!' | '<' | '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Tok::Op(match (c, chars[i + 1]) {
                        ('=', '=') => "==",
                        ('!', '=') => "!=",
                        ('<', '=') => "<=",
                        _ => ">=",
                    }));
                    i += 2;
                } else if c == '<' || c == '>' {
                    out.push(Tok::Op(if c == '<' { "<" } else { ">" }));
                    i += 1;
                } else {
                    return Err(format!("`{c}` alone is not a comparison in expression `{expr}`; use == or !="));
                }
            }
            _ if c.is_ascii_digit() || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) => {
                let start = i;
                if chars[i] == '-' { i += 1; }
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.' || chars[i] == 'e' || chars[i] == 'E' || chars[i] == '+' || chars[i] == '-') {
                    if (chars[i] == '+' || chars[i] == '-') && i > start && !matches!(chars[i - 1], 'e' | 'E') {
                        break;
                    }
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let n: f64 = text.parse().map_err(|_| format!("bad number `{text}` in expression `{expr}`"))?;
                out.push(Tok::Num(n));
            }
            _ if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '.') {
                    i += 1;
                }
                out.push(Tok::Ident(chars[start..i].iter().collect()));
            }
            _ => return Err(format!("unexpected character `{c}` in expression `{expr}`")),
        }
    }
    Ok(out)
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn field_value(row: &Map<String, Value>, name: &str) -> Value {
    let mut current: &Value = row.get(name).unwrap_or(&Value::Null);
    let mut rest = name;
    // dotted names walk nested objects; a literal key wins first (checked above)
    while let Some((head, tail)) = rest.split_once('.') {
        if row.contains_key(name) {
            return current.clone();
        }
        match current {
            Value::Object(o) => {
                current = o.get(head).unwrap_or(&Value::Null);
                rest = tail;
            }
            _ => return Value::Null,
        }
    }
    current.clone()
}

fn compare(op: &str, a: &Value, b: &Value) -> Result<Value, String> {
    Ok(match op {
        "==" => Value::Bool(match (a, b) {
            (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
            _ => a == b,
        }),
        "!=" => Value::Bool(match (a, b) {
            (Value::Number(x), Value::Number(y)) => x.as_f64() != y.as_f64(),
            _ => a != b,
        }),
        "<" | ">" | "<=" | ">=" => {
            let ord = match (a, b) {
                (Value::Number(x), Value::Number(y)) => x.as_f64().partial_cmp(&y.as_f64()),
                (Value::String(x), Value::String(y)) => Some(x.cmp(y)),
                _ => None,
            };
            let Some(ord) = ord else {
                return Err(format!("cannot compare {} with {} using {op}", kind_of(a), kind_of(b)));
            };
            use std::cmp::Ordering::*;
            Value::Bool(match op {
                "<" => ord == Less,
                ">" => ord == Greater,
                "<=" => ord != Greater,
                _ => ord != Less,
            })
        }
        _ => return Err(format!("unknown comparison `{op}`")),
    })
}

fn call_function(name: &str, args: Vec<Value>, row: &Map<String, Value>, expr: &str) -> Result<Value, String> {
    let text = |v: &Value| -> String {
        match v {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        }
    };
    let num = |v: &Value| -> Result<f64, String> {
        v.as_f64().ok_or_else(|| format!("`{name}` needs a number in expression `{expr}`"))
    };
    let one = |args: &Vec<Value>| -> Result<Value, String> {
        args.first().cloned().ok_or_else(|| format!("`{name}` needs one argument in expression `{expr}`"))
    };
    Ok(match name {
        "len" => {
            let v = &one(&args)?;
            json!(match v {
                Value::String(s) => s.chars().count(),
                Value::Array(a) => a.len(),
                Value::Object(o) => o.len(),
                Value::Null => 0,
                other => other.to_string().chars().count(),
            })
        }
        "lower" => Value::String(text(&one(&args)?).to_lowercase()),
        "upper" => Value::String(text(&one(&args)?).to_uppercase()),
        "trim" => Value::String(text(&one(&args)?).trim().to_owned()),
        "contains" => {
            let hay = &one(&args)?;
            let needle = args.get(1).ok_or_else(|| format!("`contains` needs two arguments in expression `{expr}`"))?;
            Value::Bool(match hay {
                Value::String(s) => s.contains(&text(needle)),
                Value::Array(items) => items.contains(needle),
                _ => text(hay).contains(&text(needle)),
            })
        }
        "starts_with" => Value::Bool(text(&one(&args)?).starts_with(&text(args.get(1).ok_or("`starts_with` needs two arguments")?))),
        "ends_with" => Value::Bool(text(&one(&args)?).ends_with(&text(args.get(1).ok_or("`ends_with` needs two arguments")?))),
        "has" => {
            let field = text(&one(&args)?);
            match args.get(1) {
                Some(Value::String(_)) | Some(Value::Number(_)) => {
                    let needle = args[1].clone();
                    match field_value(row, &field) {
                        Value::Array(items) => Value::Bool(items.contains(&needle)),
                        other => Value::Bool(other == needle),
                    }
                }
                _ => Value::Bool(field_value(row, &field) != Value::Null),
            }
        }
        "is_number" => Value::Bool(one(&args)?.is_number()),
        "is_string" => Value::Bool(one(&args)?.is_string()),
        "is_array" => Value::Bool(one(&args)?.is_array()),
        "is_object" => Value::Bool(one(&args)?.is_object()),
        "abs" => json!(num(&one(&args)?)?.abs()),
        "min" => {
            let mut best: Option<f64> = None;
            for a in &args {
                let n = num(a)?;
                best = Some(best.map_or(n, |b| b.min(n)));
            }
            json!(best.ok_or_else(|| format!("`min` needs an argument in expression `{expr}`"))?)
        }
        "max" => {
            let mut best: Option<f64> = None;
            for a in &args {
                let n = num(a)?;
                best = Some(best.map_or(n, |b| b.max(n)));
            }
            json!(best.ok_or_else(|| format!("`max` needs an argument in expression `{expr}`"))?)
        }
        "score" => {
            // The score of a row, as a number field `score` or one written by a scoring block.
            let v = if args.is_empty() { field_value(row, "score") } else { one(&args)? };
            json!(v.as_f64().unwrap_or(0.0))
        }
        other => return Err(format!("unknown function `{other}` in expression `{expr}` (allowed: len, lower, upper, trim, contains, starts_with, ends_with, has, is_number, is_string, is_array, is_object, abs, min, max, score)")),
    })
}

fn parse_or(tokens: &[Tok], pos: &mut usize, row: &Map<String, Value>, expr: &str) -> Result<Value, String> {
    let mut left = parse_and(tokens, pos, row, expr)?;
    while matches!(tokens.get(*pos), Some(Tok::Ident(w)) if w == "or") {
        *pos += 1;
        let right = parse_and(tokens, pos, row, expr)?;
        left = Value::Bool(truthy(&left) || truthy(&right));
    }
    Ok(left)
}

fn parse_and(tokens: &[Tok], pos: &mut usize, row: &Map<String, Value>, expr: &str) -> Result<Value, String> {
    let mut left = parse_cmp(tokens, pos, row, expr)?;
    while matches!(tokens.get(*pos), Some(Tok::Ident(w)) if w == "and") {
        *pos += 1;
        let right = parse_cmp(tokens, pos, row, expr)?;
        left = Value::Bool(truthy(&left) && truthy(&right));
    }
    Ok(left)
}

fn parse_cmp(tokens: &[Tok], pos: &mut usize, row: &Map<String, Value>, expr: &str) -> Result<Value, String> {
    if matches!(tokens.get(*pos), Some(Tok::Ident(w)) if w == "not") {
        *pos += 1;
        let inner = parse_cmp(tokens, pos, row, expr)?;
        return Ok(Value::Bool(!truthy(&inner)));
    }
    let left = parse_atom(tokens, pos, row, expr)?;
    if let Some(Tok::Op(op)) = tokens.get(*pos) {
        let op = *op;
        *pos += 1;
        let right = parse_atom(tokens, pos, row, expr)?;
        return compare(op, &left, &right);
    }
    Ok(left)
}

fn parse_atom(tokens: &[Tok], pos: &mut usize, row: &Map<String, Value>, expr: &str) -> Result<Value, String> {
    match tokens.get(*pos) {
        Some(Tok::Num(n)) => {
            *pos += 1;
            Ok(json!(*n))
        }
        Some(Tok::Str(s)) => {
            *pos += 1;
            Ok(Value::String(s.clone()))
        }
        Some(Tok::LParen) => {
            *pos += 1;
            let v = parse_or(tokens, pos, row, expr)?;
            if tokens.get(*pos) != Some(&Tok::RParen) {
                return Err(format!("missing `)` in expression `{expr}`"));
            }
            *pos += 1;
            Ok(v)
        }
        Some(Tok::Ident(name)) => {
            let name = name.clone();
            *pos += 1;
            match name.as_str() {
                "true" => return Ok(Value::Bool(true)),
                "false" => return Ok(Value::Bool(false)),
                "null" => return Ok(Value::Null),
                "and" | "or" | "not" => return Err(format!("unexpected `{name}` in expression `{expr}`")),
                _ => {}
            }
            if tokens.get(*pos) == Some(&Tok::LParen) {
                *pos += 1;
                let mut args = Vec::new();
                if tokens.get(*pos) != Some(&Tok::RParen) {
                    loop {
                        args.push(parse_or(tokens, pos, row, expr)?);
                        if tokens.get(*pos) == Some(&Tok::Comma) {
                            *pos += 1;
                            continue;
                        }
                        break;
                    }
                }
                if tokens.get(*pos) != Some(&Tok::RParen) {
                    return Err(format!("missing `)` after the arguments of `{name}` in expression `{expr}`"));
                }
                *pos += 1;
                return call_function(&name, args, row, expr);
            }
            Ok(field_value(row, &name))
        }
        _ => Err(format!("expected a value in expression `{expr}`")),
    }
}

/// Substitutes `{field}` references in a template from a row. `{{` and `}}` are literal braces.
/// A missing field is an error that names it; the caller decides whether that drops the row.
pub fn render(template: &str, row: &Map<String, Value>) -> Result<String, String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let tail = &rest[open..];
        if let Some(stripped) = tail.strip_prefix("{{") {
            out.push('{');
            rest = stripped;
            continue;
        }
        if let Some(close) = tail.find('}') {
            let name = tail[1..close].trim();
            if name.is_empty() {
                return Err("an empty {} reference in a template".to_owned());
            }
            let value = field_value(row, name);
            if value == Value::Null {
                return Err(format!("the row has no field `{name}`"));
            }
            out.push_str(&match &value {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            rest = &tail[close + 1..];
        } else {
            return Err(format!("unclosed `{{` in template `{template}`"));
        }
    }
    out.push_str(rest);
    Ok(out.replace("}}", "}"))
}

// ---------------------------------------------------------------------------------------------------------------
// Sources: files, the hub, web pages and inline rows, streaming one row at a time.
// ---------------------------------------------------------------------------------------------------------------

/// How a run asks a model. The server and the CLI supply an implementation; the recipe engine
/// itself never loads a model. `rows` are the rendered prompts of one block, in order; the reply
/// for each row comes back in the same order. A failed row is `Err(reason)` and stays in the run.
pub trait Generator: Send + Sync {
    /// Streaming refill generation: prompts arrive one at a time through `next_prompt`, up to
    /// `concurrency` requests stay in flight, each finished row is reported through `on_row`
    /// as soon as it finishes (any order), and `cancelled` aborts in-flight requests. `None`
    /// from `next_prompt` means "no prompt right now": the caller may ask again after the
    /// next finish (its reorder buffer is full), and only ends the input by never returning
    /// `Some` again once it is exhausted. This is the one required method: every host
    /// implements refill.
    #[allow(clippy::too_many_arguments)]
    fn generate_stream(
        &self,
        next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
        concurrency: usize,
        cancelled: &std::sync::Arc<AtomicBool>,
        on_row: &mut dyn FnMut(u64, Result<String, String>),
    );

    /// Batch convenience over generate_stream (tests, CLI chunking): collects in input order.
    fn generate(&self, rows: &[Map<String, Value>], cancelled: &std::sync::Arc<AtomicBool>) -> Vec<Result<String, String>> {
        let mut out: Vec<Option<Result<String, String>>> = vec![None; rows.len()];
        let mut iter = rows.iter().enumerate();
        self.generate_stream(
            &mut || iter.next().map(|(i, r)| (i as u64, r.clone())),
            4,
            cancelled,
            &mut |index, reply| {
                if (index as usize) < out.len() {
                    out[index as usize] = Some(reply);
                }
            },
        );
        out.into_iter().map(|o| o.unwrap_or_else(|| Err("cancelled".to_owned()))).collect()
    }
}

/// Everything a run needs from its surroundings.
pub trait Host: Send + Sync {
    /// Reads a local file fully (documents, small sources). The host decides the path rules.
    fn read_file(&self, path: &str) -> Result<Vec<u8>, String>;
    /// Opens a local source file as a stream (JSONL/CSV/TSV sources stream row by row; the
    /// host decides the path rules). Default: read the file through read_file.
    fn open_file(&self, path: &str) -> Result<Box<dyn std::io::Read + Send>, String> {
        Ok(Box::new(std::io::Cursor::new(self.read_file(path)?)))
    }
    /// Downloads one Hub dataset file to a local path (streamed, bounded memory).
    fn hub_download_to(&self, dataset: &str, revision: &str, file: &str, dest: &Path) -> Result<(), String> {
        let bytes = self.hub_file(dataset, revision, file)?;
        std::fs::write(dest, bytes).map_err(|e| e.to_string())
    }
    /// Extracts text from a document (PDF, DOCX, TXT, MD, ...), chunked by the caller.
    fn extract_text(&self, name: &str, bytes: &[u8]) -> Result<String, String>;
    /// Fetches a web page as readable text, through the server's fetch rules (public addresses only).
    fn fetch_text(&self, url: &str) -> Result<String, String>;
    /// Downloads one file of a Hub dataset repository.
    fn hub_file(&self, dataset: &str, revision: &str, file: &str) -> Result<Vec<u8>, String>;
    /// Lists the files of a Hub dataset repository.
    fn hub_files(&self, dataset: &str, revision: &str) -> Result<Vec<String>, String>;
    /// The model for a generate/score block: `provider` names a configured provider (its model id
    /// comes from the block), otherwise the local model of the server or the CLI `--model`.
    fn generator(&self, block: &Value) -> Result<std::sync::Arc<dyn Generator>, String>;
    /// Token count of a text with the chosen model's tokenizer; None when no model is loaded.
    fn token_count(&self, text: &str) -> Option<usize>;
    /// Whether the web tools of this server are switched off.
    fn web_disabled(&self) -> bool {
        false
    }
}

/// One line of a JSONL stream held while a block works on it (bounded memory: one row at a time,
/// except where a block must see all rows, which spools to disk instead).
pub struct RowStream {
    reader: Box<dyn std::io::BufRead>,
    #[allow(dead_code)]
    path: Option<PathBuf>,
}

impl RowStream {
    fn chain(streams: Vec<RowStream>) -> Self {
        Self { reader: Box::new(BufReader::with_capacity(1 << 16, ChainReader { streams: streams.into_iter().collect::<std::collections::VecDeque<RowStream>>(), current: String::new(), pos: 0 })), path: None }
    }

    fn from_reader(reader: Box<dyn std::io::BufRead>) -> Self {
        Self { reader, path: None }
    }
    fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { reader: Box::new(std::io::Cursor::new(bytes)), path: None }
    }
    fn from_file(path: &Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        Ok(Self { reader: Box::new(BufReader::with_capacity(1 << 16, file)), path: Some(path.to_path_buf()) })
    }
}


struct ChainReader {
    streams: std::collections::VecDeque<RowStream>,
    current: String,
    pos: usize,
}

impl std::io::Read for ChainReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        use std::io::BufRead;
        loop {
            if self.pos < self.current.len() {
                let end = (self.pos + out.len()).min(self.current.len());
                out[..end - self.pos].copy_from_slice(&self.current.as_bytes()[self.pos..end]);
                let n = end - self.pos;
                self.pos = end;
                return Ok(n);
            }
            self.current.clear();
            self.pos = 0;
            match self.streams.front_mut() {
                Some(front) => {
                    let mut line = String::new();
                    match front.reader.read_line(&mut line) {
                        Ok(0) => {
                            self.streams.pop_front();
                        }
                        Ok(_) => {
                            self.current = line;
                        }
                        Err(e) => return Err(e),
                    }
                }
                None => return Ok(0),
            }
        }
    }
}

impl Iterator for RowStream {
    type Item = Result<Map<String, Value>, String>;
    fn next(&mut self) -> Option<Self::Item> {
        // One line at a time; a malformed line becomes an error row and the stream continues.
        let mut line = String::new();
        match self.reader.read_line(&mut line) {
            Ok(0) => None,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    return self.next();
                }
                Some(match serde_json::from_str::<Value>(trimmed) {
                    Ok(Value::Object(map)) => Ok(map),
                    Ok(_) => Err("a row is not a JSON object".to_owned()),
                    Err(e) => Err(format!("bad JSON row: {e}")),
                })
            }
            Err(e) => Some(Err(format!("cannot read a row: {e}"))),
        }
    }
}

fn spool(rows: impl Iterator<Item = Result<Map<String, Value>, String>>, dir: &Path, name: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let path = dir.join(name);
    let tmp = dir.join(format!("{name}.tmp{}-{}", std::process::id(), now_ms()));
    let file = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(1 << 16, file);
    for row in rows {
        let row = row?;
        writer.write_all(serde_json::to_string(&Value::Object(row)).map_err(|e| e.to_string())?.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    drop(writer);
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    Ok(path)
}

#[allow(dead_code)]
fn rows_text(text: &str) -> Vec<Map<String, Value>> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(line) {
            out.push(map);
        }
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Splits text into pieces at paragraph and sentence ends, each at most `max_chars` long.
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let max = max_chars.max(1);
    let mut pieces: Vec<String> = Vec::new();
    let mut current = String::new();
    for para in text.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        if current.len() + para.len() + 2 <= max {
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(para);
            continue;
        }
        if !current.is_empty() {
            pieces.push(std::mem::take(&mut current));
        }
        if para.len() <= max {
            current = para.to_owned();
            continue;
        }
        // Long paragraph: cut at sentence ends, then hard at the cap.
        let mut rest = para;
        while rest.len() > max {
            let window = &rest[..max.min(rest.len())];
            let cut = [". ", "! ", "? ", "\n"]
                .iter()
                .filter_map(|end| window.rfind(end).map(|p| p + end.len()))
                .max()
                .unwrap_or(max);
            let mut at = cut.min(rest.len());
            while at > 0 && !rest.is_char_boundary(at) {
                at -= 1;
            }
            pieces.push(rest[..at].trim().to_owned());
            rest = rest[at..].trim_start();
        }
        current = rest.to_owned();
    }
    if !current.trim().is_empty() {
        pieces.push(current);
    }
    pieces
}

fn csv_rows(text: &str, delimiter: u8) -> Result<Vec<Map<String, Value>>, String> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut quoted = false;
    while i < bytes.len() {
        let b = bytes[i];
        if quoted {
            if b == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    field.push('"');
                    i += 2;
                    continue;
                }
                quoted = false;
                i += 1;
                continue;
            }
            field.push(b as char);
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                quoted = true;
                i += 1;
            }
            x if x == delimiter => {
                row.push(std::mem::take(&mut field));
                i += 1;
            }
            b'\r' => i += 1,
            b'\n' => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
                i += 1;
            }
            _ => {
                // Multi-byte characters: push the whole UTF-8 scalar.
                let ch_len = utf8_len(b);
                let end = (i + ch_len).min(bytes.len());
                field.push_str(std::str::from_utf8(&bytes[i..end]).map_err(|_| "the file is not valid UTF-8 text".to_owned())?);
                i = end;
            }
        }
    }
    if quoted {
        return Err("unterminated quoted field in the CSV file".to_owned());
    }
    row.push(field);
    rows.push(row);
    rows.retain(|r| r.iter().any(|c| !c.trim().is_empty()));
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let header: Vec<String> = rows[0].iter().map(|h| h.trim().to_owned()).collect();
    let mut out = Vec::new();
    for (index, cells) in rows.into_iter().skip(1).enumerate() {
        if cells.len() > header.len() {
            return Err(format!("CSV row {} has {} cells but the header has {}", index + 2, cells.len(), header.len()));
        }
        let mut map = Map::new();
        for (col, name) in header.iter().enumerate() {
            let value = cells.get(col).cloned().unwrap_or_default();
            map.insert(name.clone(), Value::String(value));
        }
        out.push(map);
    }
    Ok(out)
}

fn utf8_len(first: u8) -> usize {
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


// ---------------------------------------------------------------------------------------------------------------
// Rules: schema, regular expression, length, language, duplicates, score threshold, expressions.
// A failed rule keeps the row in the problems file with its reason (in a check block) or drops it
// into the problems file (in a filter block). Nothing is dropped silently.
// ---------------------------------------------------------------------------------------------------------------

fn row_text(row: &Map<String, Value>, field: &str) -> String {
    match field_value(row, field) {
        Value::String(s) => s,
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn guess_language(text: &str) -> &'static str {
    // Script ranges first, then stop-word counts for the Latin-script languages. This is a
    // row filter, not a detector library: the sets below cover the ten interface languages.
    let mut scripts = [0usize; 6]; // cjk, kana, hangul, cyrillic, hebrew/arabic, latin
    for ch in text.chars() {
        let c = ch as u32;
        match c {
            0x4E00..=0x9FFF | 0x3400..=0x4DBF => scripts[0] += 1,
            0x3040..=0x30FF => scripts[1] += 1,
            0xAC00..=0xD7AF => scripts[2] += 1,
            0x0400..=0x04FF => scripts[3] += 1,
            0x0590..=0x05FF | 0x0600..=0x06FF | 0x0750..=0x077F => scripts[4] += 1,
            _ if ch.is_alphabetic() => scripts[5] += 1,
            _ => {}
        }
    }
    let best = scripts.iter().enumerate().max_by_key(|(_, &n)| n).map(|(i, _)| i).unwrap_or(5);
    let by_script = ["zh", "ja", "ko", "ru", "he", "latin"][best];
    if by_script != "latin" {
        return by_script;
    }
    let lower: String = text.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()).collect();
    let sets: [(&str, &[&str]); 5] = [
        ("en", &["the", "is", "and", "of", "to", "a", "in", "that", "it", "for"]),
        ("de", &["der", "die", "und", "ist", "ein", "eine", "das", "nicht", "mit", "von"]),
        ("fr", &["le", "la", "et", "est", "un", "une", "des", "les", "dans", "pour"]),
        ("es", &["el", "la", "y", "es", "un", "una", "de", "los", "en", "para"]),
        ("pt", &["o", "a", "e", "é", "um", "uma", "de", "os", "em", "para"]),
    ];
    let mut best_lang = "en";
    let mut best_score = 0usize;
    for (lang, stops) in sets {
        let score = words.iter().filter(|w| stops.contains(w)).count();
        if score > best_score {
            best_score = score;
            best_lang = lang;
        }
    }
    best_lang
}

fn normalize_key(text: &str) -> String {
    let mut out = String::new();
    let mut last_space = true;
    for ch in text.chars().flat_map(|c| c.to_lowercase()) {
        if ch.is_alphanumeric() {
            out.push(ch);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_owned()
}

fn shingle_hashes(text: &str) -> Vec<u64> {
    let normalized = normalize_key(text);
    let words: Vec<&str> = normalized.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    if words.len() < 3 {
        return vec![words.join(" ").bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))];
    }
    words
        .windows(3)
        .map(|w| {
            let joined = w.join(" ");
            joined.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
        })
        .collect()
}

#[allow(dead_code)]
fn jaccard(a: &HashSet<u64>, b: &HashSet<u64>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union == 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Near-duplicate index (review points 12 and 5): 128 MinHash permutations kept as u16
/// values in one flat table (256 bytes per row), banded for the rule threshold (band width 4:
/// 32 bands). Candidates sharing a band are verified EXACTLY on their texts, which the caller
/// keeps in its spool by row position (8 bytes per row there, never the texts in memory): a
/// row is removed only when the exact Jaccard similarity of the two shingle sets reaches the
/// threshold, so nothing below the threshold is ever removed (review point 5). The signature
/// estimate only gates candidates; banding chooses most true pairs (a pair at similarity s
/// shares a band with probability 1 - (1 - s^4)^32: 0.9999 at s=0.9, 0.9997 at s=0.8, 0.92 at
/// s=0.5 — pairs below the banding reach are missed, pairs above it are decided exactly).
pub const MINHASH_PERMUTATIONS: usize = 128;
pub const MINHASH_BAND_WIDTH: usize = 4;
pub const MINHASH_BANDS: usize = MINHASH_PERMUTATIONS / MINHASH_BAND_WIDTH;

fn minhash_signature(shingles: &[u64]) -> Vec<u16> {
    let mut sig = vec![u16::MAX; MINHASH_PERMUTATIONS];
    let mut unique: Vec<u64> = shingles.to_vec();
    unique.sort_unstable();
    unique.dedup();
    for (perm, slot) in sig.iter_mut().enumerate() {
        let mut state = 0x243F_6A88_85A3_08D3u64 ^ (perm as u64).wrapping_mul(STREAM_STEP);
        let a = splitmix(&mut state) | 1;
        let b = splitmix(&mut state);
        let mut best = u64::MAX;
        for &h in &unique {
            let v = a.wrapping_mul(h).wrapping_add(b);
            if v < best {
                best = v;
            }
        }
        *slot = (best >> 48) as u16;
    }
    sig
}

fn signature_similarity(a: &[u16], b: &[u16]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let equal = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    equal as f64 / a.len().min(b.len()).max(1) as f64
}

/// Exact Jaccard similarity of two shingle sets (the verification step).
pub fn shingle_jaccard(a: &[u64], b: &[u64]) -> f64 {
    let set_a: HashSet<u64> = a.iter().copied().collect();
    let set_b: HashSet<u64> = b.iter().copied().collect();
    jaccard(&set_a, &set_b)
}

/// Flat near-duplicate index: signatures in one table, band buckets of row numbers. The
/// caller verifies candidates exactly (see apply_rule) before rejecting a row.
pub struct NearIndex {
    signatures: Vec<u16>,
    rows: usize,
    bands: Vec<HashMap<u64, Vec<usize>>>,
}

impl NearIndex {
    pub fn new() -> Self {
        Self { signatures: Vec::new(), rows: 0, bands: (0..MINHASH_BANDS).map(|_| HashMap::new()).collect() }
    }

    fn band_key(sig: &[u16], band: usize) -> u64 {
        let per = MINHASH_BAND_WIDTH;
        let mut h = 0xcbf29ce484222325u64 ^ (band as u64).wrapping_mul(0x100000001b3);
        for &v in &sig[band * per..(band + 1) * per] {
            h = (h ^ v as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    fn signature(&self, row: usize) -> &[u16] {
        &self.signatures[row * MINHASH_PERMUTATIONS..(row + 1) * MINHASH_PERMUTATIONS]
    }

    /// Candidate earlier rows sharing a band with `sig`, most similar first. The caller
    /// verifies each candidate's exact similarity before rejecting.
    pub fn candidates(&self, sig: &[u16], threshold: f64) -> Vec<usize> {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut out: Vec<(usize, f64)> = Vec::new();
        for (band, buckets) in self.bands.iter().enumerate() {
            let key = Self::band_key(sig, band);
            if let Some(rows) = buckets.get(&key) {
                for &row in rows {
                    if seen.insert(row) {
                        let sim = signature_similarity(sig, self.signature(row));
                        if sim >= threshold * 0.75 {
                            out.push((row, sim));
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out.into_iter().map(|(r, _)| r).collect()
    }

    pub fn insert(&mut self, sig: Vec<u16>) {
        let row = self.rows;
        for (band, buckets) in self.bands.iter_mut().enumerate() {
            let key = Self::band_key(&sig, band);
            buckets.entry(key).or_default().push(row);
        }
        self.signatures.extend_from_slice(&sig);
        self.rows += 1;
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Bytes held by the flat signature table (the band maps excluded).
    pub fn signature_bytes(&self) -> usize {
        self.signatures.len() * 2
    }
}

impl Default for NearIndex {
    fn default() -> Self {
        Self::new()
    }
}

/// The verdict of one rule on one row. The two cases must never mix: a rejection says the row
/// is bad and the run continues with the next row, while a failure says the run itself cannot
/// continue (a spool write failed, a candidate text could not be read back, the rule is
/// malformed) and ends the run with an error. Folding both into one `Err(String)` once turned
/// a failed check into a silently rejected row, and a silently lost duplicate into a kept row.
/// Verifies one near-duplicate candidate: given the rule index, the current row's text and
/// the candidate's spool position, returns its exact similarity (None when the kept text
/// cannot be obtained). An Err from the closure fails the run.
pub type RuleVerify<'a> = &'a mut dyn FnMut(usize, &str, &str) -> Result<Option<f64>, String>;

pub enum RuleOutcome {
    /// The row passes this rule.
    Kept,
    /// The row is rejected, with the reason written to the problems file.
    Rejected(String),
    /// The run has failed; the string names the cause.
    Failed(String),
}

/// Applies one rule. `rule_index` is the position of this rule in the block's rule list: the
/// duplicate verification reads the spool of exactly that rule, never the spool of another
/// rule that happens to share the field name.
pub fn apply_rule(
    rule: &Value,
    rule_index: usize,
    row: &Map<String, Value>,
    state: &mut DupState,
    verify: RuleVerify,
) -> RuleOutcome {
    let ty = rule.get("type").and_then(Value::as_str).unwrap_or_default();
    let field = rule.get("field").and_then(Value::as_str).unwrap_or("");
    let reject = |reason: String| RuleOutcome::Rejected(reason);
    let malformed = |reason: &str| RuleOutcome::Failed(format!("the `{ty}` rule is malformed: {reason}"));
    match ty {
        "regex" => {
            let Some(pattern) = rule.get("pattern").and_then(Value::as_str) else {
                return malformed("a regex rule has no `pattern`");
            };
            let re = match regex::Regex::new(pattern) {
                Ok(re) => re,
                Err(e) => return malformed(&format!("bad regex `{pattern}`: {e}")),
            };
            if !re.is_match(&row_text(row, field)) {
                return reject(format!("field `{field}` does not match /{pattern}/"));
            }
            RuleOutcome::Kept
        }
        "schema" => {
            let Some(schema) = rule.get("schema") else {
                return malformed("a schema rule has no `schema`");
            };
            let validator = match jsonschema::validator_for(schema) {
                Ok(v) => v,
                Err(e) => return malformed(&format!("bad JSON schema: {e}")),
            };
            if let Some(error) = validator.iter_errors(&Value::Object(row.clone())).next() {
                return reject(format!("row does not match the schema: {error}"));
            }
            RuleOutcome::Kept
        }
        "length" => {
            let text = row_text(row, field);
            let len = text.chars().count();
            if let Some(min) = rule.get("min_chars").and_then(Value::as_u64) {
                if (len as u64) < min {
                    return reject(format!("field `{field}` has {len} characters, fewer than {min}"));
                }
            }
            if let Some(max) = rule.get("max_chars").and_then(Value::as_u64) {
                if (len as u64) > max {
                    return reject(format!("field `{field}` has {len} characters, more than {max}"));
                }
            }
            if let Some(min) = rule.get("min_words").and_then(Value::as_u64) {
                let words = text.split_whitespace().count() as u64;
                if words < min {
                    return reject(format!("field `{field}` has {words} words, fewer than {min}"));
                }
            }
            if let Some(max) = rule.get("max_words").and_then(Value::as_u64) {
                let words = text.split_whitespace().count() as u64;
                if words > max {
                    return reject(format!("field `{field}` has {words} words, more than {max}"));
                }
            }
            RuleOutcome::Kept
        }
        "language" => {
            let want = rule.get("lang").and_then(Value::as_str).unwrap_or("en");
            let got = guess_language(&row_text(row, field));
            if got != want {
                return reject(format!("field `{field}` looks like {got}, not {want}"));
            }
            RuleOutcome::Kept
        }
        "duplicate" => {
            let text = row_text(row, field);
            let near = rule.get("near").and_then(Value::as_f64).filter(|v| *v > 0.0 && *v <= 1.0);
            if rule.get("near").is_some() && near.is_none() {
                return malformed("`near` must be a number between 0 and 1");
            }
            if let Some(threshold) = near {
                let shingles = shingle_hashes(&text);
                if shingles.is_empty() {
                    // No text to compare: nothing is inserted and nothing is spooled, so the
                    // index and the spool stay aligned (both skip this row).
                    return RuleOutcome::Kept;
                }
                let sig = minhash_signature(&shingles);
                // Candidates are verified EXACTLY on their texts (the caller reads them from
                // this rule's spool by position): a row is removed only at exact similarity
                // >= threshold. The candidate gate is the signature estimate at 0.75 times
                // the threshold, so a pair whose MinHash estimate runs low is never verified
                // and stays: at the threshold itself the estimate (128 values) is within
                // about 0.09 of the true similarity, so this misses only pairs the estimate
                // scores well below the threshold; identical texts (estimate 1.0) are always
                // found. A read error during verification fails the run; it is never
                // a silent "no duplicate" and never a rejection of this row.
                for candidate in state.index.candidates(&sig, threshold) {
                    match verify(rule_index, &text, &candidate.to_string()) {
                        Ok(Some(exact)) => {
                            if exact >= threshold {
                                return reject(format!("near duplicate of an earlier row (exact similarity {exact:.2} at least {threshold})"));
                            }
                        }
                        Ok(None) => {
                            return RuleOutcome::Failed(format!("cannot verify near-duplicate candidate row {candidate} of rule {rule_index}: its kept text is unreadable"));
                        }
                        Err(e) => {
                            return RuleOutcome::Failed(format!("cannot verify near-duplicate candidate row {candidate} of rule {rule_index}: {e}"));
                        }
                    }
                }
                state.index.insert(sig);
                state.inserted += 1;
                state.spool_pending = true;
                return RuleOutcome::Kept;
            }
            let key = sha256_hex(normalize_key(&text).as_bytes());
            if !state.seen.insert(key) {
                return reject(format!("exact duplicate of an earlier row in field `{field}`"));
            }
            state.inserted += 1;
            state.spool_pending = true;
            RuleOutcome::Kept
        }
        "score" => {
            let Some(min) = rule.get("min").and_then(Value::as_f64) else {
                return malformed("a score rule has no `min`");
            };
            let value = match rule.get("field").and_then(Value::as_str) {
                Some(f) => field_value(row, f).as_f64(),
                None => row.get("score").and_then(Value::as_f64),
            };
            let Some(value) = value else {
                return malformed("the row has no numeric score field");
            };
            if value < min {
                return reject(format!("score {value} is below {min}"));
            }
            RuleOutcome::Kept
        }
        "expr" => {
            let Some(expr) = rule.get("expr").and_then(Value::as_str) else {
                return malformed("an expr rule has no `expr`");
            };
            match evaluate(expr, row) {
                Ok(value) => {
                    if truthy(&value) {
                        RuleOutcome::Kept
                    } else {
                        reject(format!("expression `{expr}` is false"))
                    }
                }
                Err(e) => RuleOutcome::Failed(format!("the expr rule `{expr}` could not be evaluated: {e}")),
            }
        }
        other => RuleOutcome::Failed(format!("unknown rule type `{other}`")),
    }
}

/// Applies every rule of a filter/check block to one row, in order. `states` holds one entry
/// per rule (built once before the row loop), so a duplicate rule keeps its index and its
/// spool for the whole block. Stops at the first rejection; a failure anywhere fails the run.
fn apply_rules(
    rules: &[Value],
    row: &Map<String, Value>,
    states: &mut [DupState],
    verify: RuleVerify,
) -> RuleOutcome {
    for (i, rule) in rules.iter().enumerate() {
        match apply_rule(rule, i, row, &mut states[i], verify) {
            RuleOutcome::Kept => {}
            stop => return stop,
        }
    }
    RuleOutcome::Kept
}
/// Per-duplicate-rule state (review point 1): one exact-seen set and one near index per
/// duplicate rule, so positions never shift between rules and each rule verifies on its own
/// field. The kept texts themselves stay on disk (spool); only offsets live here via the caller.
pub struct DupState {
    pub seen: HashSet<String>,
    pub index: NearIndex,
    pub inserted: usize,
    /// Set when this rule inserted the current row into its index/set: the caller owes this
    /// rule's spool one line for that row (insert order must equal spool order per rule).
    pub spool_pending: bool,
}

impl DupState {
    pub fn new() -> Self {
        Self { seen: HashSet::new(), index: NearIndex::new(), inserted: 0, spool_pending: false }
    }
}

impl Default for DupState {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Blocks and the run
// ---------------------------------------------------------------------------------------------------------------

use std::sync::atomic::{AtomicBool, Ordering};

/// Progress of a run, reported to the caller (a job in the server, a CLI bar on stderr).
#[derive(Debug, Clone)]
pub struct Progress {
    pub block: String,
    pub kind: String,
    pub done: u64,
    pub total: Option<u64>,
    pub kept: u64,
    pub problems: u64,
}

impl Progress {
    pub fn to_json(&self) -> Value {
        json!({
            "block": self.block, "kind": self.kind, "done": self.done, "total": self.total,
            "kept": self.kept, "problems": self.problems,
        })
    }
}

/// The result of a finished run. Paths are inside the run directory until the caller renames or
/// publishes them; `final_path` appears only after a successful finish.
pub struct RunOutcome {
    pub output_path: PathBuf,
    pub eval_path: Option<PathBuf>,
    pub problems_path: PathBuf,
    pub manifest_path: PathBuf,
    pub rows: u64,
    pub problems: u64,
    pub cancelled: bool,
    pub error: Option<String>,
    pub counts: Vec<Value>,
}

struct Sink {
    writer: Option<BufWriter<std::fs::File>>,
    #[allow(dead_code)]
    path: PathBuf,
}

impl Sink {
    fn new(path: PathBuf) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
        Ok(Self { writer: Some(BufWriter::with_capacity(1 << 16, file)), path })
    }
    fn write_row(&mut self, row: &Map<String, Value>) -> Result<(), String> {
        let Some(w) = self.writer.as_mut() else {
            return Err("the run is closed".to_owned());
        };
        w.write_all(serde_json::to_string(&Value::Object(row.clone())).map_err(|e| e.to_string())?.as_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())
    }
    fn finish(mut self) -> Result<(), String> {
        if let Some(mut w) = self.writer.take() {
            w.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// SplitMix64 step: the same seed gives the same shuffle, sample and split, on every run.
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(STREAM_STEP);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn shuffle_positions(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    for i in (1..n).rev() {
        let j = (splitmix(&mut state) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}

/// Row total of a block's input when it is known before running (inline rows, previous spool
/// line count is not knowable cheaply, so chained blocks report None). Used for progress.
fn block_total(block: &Value, previous: &HashMap<String, PathBuf>) -> Option<u64> {
    let kind = block.get("kind").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "inline" | "rows" => block.get("rows").and_then(Value::as_array).map(|a| a.len() as u64),
        "hub" => block.get("limit").and_then(Value::as_u64),
        _ => {
            if let Some(from) = str_field(block, "from") {
                previous.get(from).and_then(|p| count_lines(p).ok())
            } else {
                None
            }
        }
    }
}

fn count_lines(path: &Path) -> Result<u64, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut reader = BufReader::with_capacity(1 << 16, file);
    let mut n: u64 = 0;
    let mut buf = [0u8; 65536];
    use std::io::Read as _;
    loop {
        let read = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        n += buf[..read].iter().filter(|&&b| b == b'\n').count() as u64;
    }
    Ok(n)
}

fn block_seed(recipe: &Value, block: &Value, index: usize) -> u64 {
    block
        .get("seed")
        .and_then(Value::as_u64)
        .or_else(|| recipe.get("seed").and_then(Value::as_u64))
        .unwrap_or(3407)
        .wrapping_add((index as u64).wrapping_mul(STREAM_STEP))
}

fn ensure_jsonl(bytes: &[u8], path: &str) -> Result<Vec<u8>, String> {
    // A .json array file is accepted as a source: it is turned into JSONL here (bounded by the
    // file the caller already read). JSONL passes through unchanged.
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        let value: Value = serde_json::from_str(trimmed).map_err(|e| format!("{path}: {e}"))?;
        let Some(items) = value.as_array() else {
            return Err(format!("{path} is not a JSON array"));
        };
        let mut out = String::new();
        for item in items {
            out.push_str(&serde_json::to_string(item).map_err(|e| e.to_string())?);
            out.push('\n');
        }
        return Ok(out.into_bytes());
    }
    Ok(bytes.to_vec())
}

fn read_spool_row(path: &Path, offset: u64) -> Result<Map<String, Value>, String> {
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let mut line = String::new();
    {
        use std::io::BufRead;
        let mut reader = BufReader::new(file);
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
    }
    match serde_json::from_str::<Value>(line.trim()) {
        Ok(Value::Object(map)) => Ok(map),
        _ => Err("a spooled row could not be read back".to_owned()),
    }
}


fn jsonl_stream(host: &dyn Host, path: &str, scratch: &Path, id: &str) -> Result<RowStream, String> {
    use std::io::BufReader as BR;
    let mut reader = BR::with_capacity(1 << 16, host.open_file(path)?);
    let mut first = [0u8; 1];
    use std::io::Read as _;
    let n = reader.read(&mut first).map_err(|e| e.to_string())?;
    if n == 1 && first[0] == b'[' {
        // JSON array source: read the rest and spool it as JSONL (bounded by the file itself).
        let mut bytes = vec![b'['];
        reader.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        let rows: Vec<Map<String, Value>> = {
            let value: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
            value.as_array().map(|items| items.iter().filter_map(|v| if let Value::Object(m) = v { Some(m.clone()) } else { None }).collect()).unwrap_or_default()
        };
        return to_stream(rows, scratch, id);
    }
    let mut buffered = Vec::new();
    if n == 1 {
        buffered.push(first[0]);
    }
    Ok(RowStream::from_reader(Box::new(BR::with_capacity(1 << 16, std::io::Cursor::new(buffered).chain(reader)))))
}

fn to_stream(rows: Vec<Map<String, Value>>, scratch: &Path, id: &str) -> Result<RowStream, String> {
    // A distinct name from the block output spool ({id}.jsonl): the block truncates its own
    // output file when it starts writing, and must not cut the source it is still reading.
    let path = spool(rows.into_iter().map(Ok), scratch, &format!("{id}.src.jsonl"))?;
    RowStream::from_file(&path)
}

fn source_rows(block: &Value, id: &str, host: &dyn Host, scratch: &Path, previous: &HashMap<String, PathBuf>) -> Result<RowStream, String> {
    let kind = block.get("kind").and_then(Value::as_str).unwrap_or_default();
    match kind {
        "file" => {
            let path = str_field(block, "path").ok_or_else(|| format!("block `{id}` has no `path`"))?;
            let fmt = str_field(block, "format").unwrap_or("auto");
            let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            let fmt = if fmt == "auto" {
                match ext.as_str() {
                    "jsonl" | "ndjson" => "jsonl",
                    "csv" => "csv",
                    "tsv" => "tsv",
                    "parquet" => "parquet",
                    "txt" => "text",
                    _ => "document",
                }
            } else {
                fmt
            };
            match fmt {
                "jsonl" => jsonl_stream(host, path, scratch, id),
                "csv" => {
                    let bytes = host.read_file(path)?;
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    to_stream(csv_rows(&text, b',')?, scratch, id)
                }
                "tsv" => {
                    let bytes = host.read_file(path)?;
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    to_stream(csv_rows(&text, b'\t')?, scratch, id)
                }
                "parquet" => {
                    let bytes = host.read_file(path)?;
                    let spool_path = spool(crate::parquet_rows::rows_from_bytes(bytes)?, scratch, &format!("{id}.src.jsonl"))?;
                    RowStream::from_file(&spool_path)
                }
                "text" => {
                    let bytes = host.read_file(path)?;
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    let field = str_field(block, "field").unwrap_or("text");
                    let max = block.get("chunk_chars").and_then(Value::as_u64).unwrap_or(4000) as usize;
                    let rows: Vec<Map<String, Value>> = chunk_text(&text, max)
                        .into_iter()
                        .map(|piece| {
                            let mut m = Map::new();
                            m.insert(field.to_owned(), Value::String(piece));
                            m.insert("source".to_owned(), Value::String(path.to_owned()));
                            m
                        })
                        .collect();
                    to_stream(rows, scratch, id)
                }
                "document" => {
                    let bytes = host.read_file(path)?;
                    let name = Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path);
                    let text = host.extract_text(name, &bytes)?;
                    let field = str_field(block, "field").unwrap_or("text");
                    let max = block.get("chunk_chars").and_then(Value::as_u64).unwrap_or(4000) as usize;
                    let rows: Vec<Map<String, Value>> = chunk_text(&text, max)
                        .into_iter()
                        .map(|piece| {
                            let mut m = Map::new();
                            m.insert(field.to_owned(), Value::String(piece));
                            m.insert("source".to_owned(), Value::String(path.to_owned()));
                            m
                        })
                        .collect();
                    to_stream(rows, scratch, id)
                }
                other => Err(format!("block `{id}`: unknown file format `{other}`")),
            }
        }
        "hub" => {
            let dataset = str_field(block, "dataset").ok_or_else(|| format!("block `{id}` has no `dataset`"))?;
            let revision = str_field(block, "revision").unwrap_or("main");
            let only = block.get("file").and_then(Value::as_str).map(str::to_owned);
            let files = match only {
                Some(f) => vec![f],
                None => {
                    let mut all = host.hub_files(dataset, revision)?;
                    all.retain(|f| {
                        let ext = f.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                        matches!(ext.as_str(), "jsonl" | "ndjson" | "csv" | "parquet" | "json")
                    });
                    all.sort();
                    all
                }
            };
            let limit = block.get("limit").and_then(Value::as_u64);
            let download_dir = scratch.join(format!("{id}-hub"));
            std::fs::create_dir_all(&download_dir).map_err(|e| e.to_string())?;
            let mut readers: Vec<RowStream> = Vec::new();
            for (fi, file) in files.iter().enumerate() {
                if let Some(l) = limit {
                    if readers.iter().map(|_| 0u64).sum::<u64>() >= l {
                        break;
                    }
                }
                let local = download_dir.join(format!("file{fi}.dat"));
                host.hub_download_to(dataset, revision, file, &local)?;
                let ext = file.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                let mut stream = match ext.as_str() {
                    "parquet" => {
                        let bytes = std::fs::read(&local).map_err(|e| e.to_string())?;
                        let spool_path = spool(crate::parquet_rows::rows_from_bytes(bytes)?, scratch, &format!("{id}-hub{fi}.src.jsonl"))?;
                        RowStream::from_file(&spool_path)?
                    }
                    "csv" => {
                        let text = String::from_utf8_lossy(&std::fs::read(&local).map_err(|e| e.to_string())?).into_owned();
                        to_stream(csv_rows(&text, b',')?, scratch, id)?
                    }
                    _ => {
                        let bytes = std::fs::read(&local).map_err(|e| e.to_string())?;
                        RowStream::from_bytes(ensure_jsonl(&bytes, file)?)
                    }
                };
                // Tag each row with its source without buffering the file.
                let tagged_path = scratch.join(format!("{id}-hub{fi}.tagged.jsonl"));
                {
                    let mut tagged = Sink::new(tagged_path.clone())?;
                    let mut taken: u64 = 0;
                    for row in &mut stream {
                        if let Some(l) = limit {
                            if taken >= l {
                                break;
                            }
                            taken += 1;
                        }
                        let mut row = row?;
                        row.entry("_source".to_owned()).or_insert_with(|| Value::String(format!("{dataset}:{file}@{revision}")));
                        tagged.write_row(&row)?;
                    }
                    tagged.finish()?;
                }
                readers.push(RowStream::from_file(&tagged_path)?);
            }
            Ok(RowStream::chain(readers))
        }
        "web" => {
            if host.web_disabled() {
                return Err(format!("block `{id}`: the web tools are switched off on this server (FLLM_NO_WEB_TOOLS)"));
            }
            let mut urls: Vec<String> = Vec::new();
            if let Some(u) = str_field(block, "url") {
                urls.push(u.to_owned());
            }
            if let Some(items) = block.get("urls").and_then(Value::as_array) {
                for item in items {
                    if let Some(s) = item.as_str() {
                        urls.push(s.to_owned());
                    }
                }
            }
            if urls.is_empty() {
                return Err(format!("block `{id}` has no `url` or `urls`"));
            }
            let field = str_field(block, "field").unwrap_or("text");
            let max = block.get("chunk_chars").and_then(Value::as_u64).unwrap_or(4000) as usize;
            let mut rows: Vec<Map<String, Value>> = Vec::new();
            for url in &urls {
                let text = host.fetch_text(url)?;
                for piece in chunk_text(&text, max) {
                    let mut m = Map::new();
                    m.insert(field.to_owned(), Value::String(piece));
                    m.insert("url".to_owned(), Value::String(url.clone()));
                    rows.push(m);
                }
            }
            to_stream(rows, scratch, id)
        }
        "inline" | "rows" => {
            let items = block.get("rows").and_then(Value::as_array).cloned().unwrap_or_default();
            let rows: Vec<Map<String, Value>> = items
                .into_iter()
                .filter_map(|v| if let Value::Object(m) = v { Some(m) } else { None })
                .collect();
            to_stream(rows, scratch, id)
        }
        _ => {
            let from = str_field(block, "from").ok_or_else(|| format!("block `{id}` has no `from` block to read"))?;
            let path = previous.get(from).ok_or_else(|| format!("block `{id}` reads `{from}`, which has not run"))?;
            RowStream::from_file(path)
        }
    }
}

/// The kept texts of one near-duplicate rule, spooled to disk by insert position. Only the
/// byte offsets live in memory (8 bytes per inserted row); a spool write or read error fails
/// the run instead of silently dropping the text a verification needs.
struct KeptSpool {
    path: PathBuf,
    offsets: Vec<u64>,
    pos: u64,
    writer: Option<BufWriter<std::fs::File>>,
}

fn problem_row(row: &Map<String, Value>, block: &str, reason: &str) -> Map<String, Value> {
    let mut m = row.clone();
    m.insert("_block".to_owned(), Value::String(block.to_owned()));
    m.insert("_error".to_owned(), Value::String(reason.to_owned()));
    m
}

// ---------------------------------------------------------------------------------------------------------------
// Output formats
// ---------------------------------------------------------------------------------------------------------------

fn field_text(row: &Map<String, Value>, names: &[&str]) -> Option<String> {
    for name in names {
        match field_value(row, name) {
            Value::String(s) if !s.trim().is_empty() => return Some(s),
            Value::Null => {}
            other => {
                let s = other.to_string();
                if !s.trim().is_empty() {
                    return Some(s);
                }
            }
        }
    }
    None
}

fn messages_of(row: &Map<String, Value>) -> Vec<Value> {
    if let Some(Value::Array(messages)) = row.get("messages") {
        return messages.clone();
    }
    if let Some(Value::Array(convs)) = row.get("conversations") {
        let mut out = Vec::new();
        for turn in convs {
            let role = match turn.get("from").and_then(Value::as_str) {
                Some("human") => "user",
                Some("gpt") => "assistant",
                Some(other) => other,
                None => "user",
            };
            out.push(json!({"role": role, "content": turn.get("value").cloned().unwrap_or(Value::String(String::new()))}));
        }
        return out;
    }
    let system = field_text(row, &["system"]);
    let user = field_text(row, &["instruction", "user", "prompt", "question", "input"]);
    let assistant = field_text(row, &["assistant", "output", "response", "answer", "completion", "text"]);
    let mut out = Vec::new();
    if let Some(system) = system {
        out.push(json!({"role": "system", "content": system}));
    }
    if let Some(user) = user {
        out.push(json!({"role": "user", "content": user}));
    }
    if let Some(assistant) = assistant {
        out.push(json!({"role": "assistant", "content": assistant}));
    }
    out
}


/// Text of one row field that may be a plain string or a list of message turns.
/// A list joins its turn contents (the training loader reads the same forms).
fn field_turns(row: &Map<String, Value>, name: &str) -> Option<(String, Option<Vec<Value>>)> {
    match field_value(row, name) {
        Value::String(s) if !s.trim().is_empty() => Some((s, None)),
        Value::Array(turns) if !turns.is_empty() => {
            let mut texts: Vec<String> = Vec::new();
            for turn in &turns {
                if let Some(content) = turn.as_object().map(|o| o.get("content").and_then(Value::as_str).unwrap_or_default().to_owned()) {
                    texts.push(content);
                } else if let Some(s) = turn.as_str() {
                    texts.push(s.to_owned());
                }
            }
            if texts.iter().all(|s| s.is_empty()) {
                None
            } else {
                Some((texts.join("\n"), Some(turns)))
            }
        }
        _ => None,
    }
}

fn preference_parts(row: &Map<String, Value>) -> Result<PrefParts, String> {
    let (chosen_text, chosen_turns) = field_turns(row, "chosen").ok_or("the row has no chosen answer")?;
    let (rejected_text, rejected_turns) = field_turns(row, "rejected").ok_or("the row has no rejected answer")?;
    // Prompt: explicit prompt field (string or turns), or the shared prefix of messages.
    let prompt_field = field_turns(row, "prompt");
    let messages = row.get("messages").and_then(Value::as_array).cloned();
    // Decide the form: lists when any source field carries turns, strings otherwise.
    let list_form = chosen_turns.is_some() || rejected_turns.is_some() || matches!(&prompt_field, Some((_, Some(_))));
    if list_form {
        let prompt_turns: Vec<Value> = match (&prompt_field, &messages) {
            (Some((_, Some(turns))), _) => turns.clone(),
            (_, Some(msgs)) => {
                let mut turns = msgs.clone();
                if turns.last().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("assistant") {
                    turns.pop();
                }
                turns
            }
            (Some((text, None)), _) => vec![json!({"role": "user", "content": text})],
            _ => {
                // Recover the prompt as the common prefix of chosen/rejected turns.
                match (&chosen_turns, &rejected_turns) {
                    (Some(ct), Some(rt)) => {
                        let mut prefix = Vec::new();
                        for (a, b) in ct.iter().zip(rt.iter()) {
                            if a == b {
                                prefix.push(a.clone());
                            } else {
                                break;
                            }
                        }
                        if prefix.is_empty() {
                            return Err("the row has no prompt and chosen/rejected share no prompt turns".to_owned());
                        }
                        prefix
                    }
                    _ => return Err("the row has no prompt".to_owned()),
                }
            }
        };
        if prompt_turns.is_empty() {
            return Err("the row has no prompt".to_owned());
        }
        // With an explicit prompt, chosen/rejected hold ONLY the answer turns (the explicit
        // form of trl): training loss must begin at the answer, never at the repeated question.
        // Without one, the shared prefix was the prompt and is cut off the same way.
        let strip_prefix = |turns: &Option<Vec<Value>>, text: &str, prefix: &[Value]| -> Vec<Value> {
            let base: Vec<Value> = match turns {
                Some(t) => {
                    let mut common = 0usize;
                    while common < t.len() && common < prefix.len() && t[common] == prefix[common] {
                        common += 1;
                    }
                    t[common..].to_vec()
                }
                None => vec![json!({"role": "assistant", "content": text})],
            };
            if base.is_empty() {
                vec![json!({"role": "assistant", "content": text})]
            } else {
                base
            }
        };
        Ok(PrefParts {
            prompt: Value::Array(prompt_turns.clone()),
            chosen: Value::Array(strip_prefix(&chosen_turns, &chosen_text, &prompt_turns)),
            rejected: Value::Array(strip_prefix(&rejected_turns, &rejected_text, &prompt_turns)),
        })
    } else {
        let prompt_text = match (&prompt_field, &messages) {
            (Some((text, _)), _) => text.clone(),
            (_, Some(msgs)) => {
                let parts: Vec<String> = msgs
                    .iter()
                    .filter(|m| m.get("role").and_then(Value::as_str) != Some("assistant") || msgs.len() == 1)
                    .filter_map(|m| m.get("content").and_then(Value::as_str).map(str::to_owned))
                    .collect();
                parts.join("\n")
            }
            _ => field_text(row, &["instruction", "user", "question"]).ok_or("the row has no prompt")?,
        };
        if prompt_text.trim().is_empty() {
            return Err("the row has no prompt".to_owned());
        }
        Ok(PrefParts {
            prompt: Value::String(prompt_text),
            chosen: Value::String(chosen_text),
            rejected: Value::String(rejected_text),
        })
    }
}

struct PrefParts {
    prompt: Value,
    chosen: Value,
    rejected: Value,
}

fn feedback_parts(row: &Map<String, Value>) -> Result<(Value, Value, bool), String> {
    let (completion_text, completion_turns) = field_turns(row, "completion")
        .or_else(|| field_turns(row, "assistant"))
        .ok_or("the row has no completion")?;
    let label = match row.get("label") {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => match s.trim() {
            "true" | "desirable" | "good" | "yes" => true,
            "false" | "undesirable" | "bad" | "no" => false,
            _ => return Err(format!("the label `{s}` is not true or false")),
        },
        _ => return Err("the row has no boolean label".to_owned()),
    };
    let prompt_field = field_turns(row, "prompt").or_else(|| field_turns(row, "instruction"));
    let list_form = completion_turns.is_some() || matches!(&prompt_field, Some((_, Some(_))));
    if list_form {
        let prompt_turns: Vec<Value> = match &prompt_field {
            Some((_, Some(turns))) => turns.clone(),
            Some((text, None)) => vec![json!({"role": "user", "content": text})],
            None => {
                let msgs = messages_of(row);
                let turns: Vec<Value> = msgs.into_iter().filter(|m| m.get("role").and_then(Value::as_str) != Some("assistant")).collect();
                if turns.is_empty() {
                    return Err("the row has no prompt".to_owned());
                }
                turns
            }
        };
        let completion = match completion_turns {
            Some(t) => {
                let mut common = 0usize;
                while common < t.len() && common < prompt_turns.len() && t[common] == prompt_turns[common] {
                    common += 1;
                }
                let rest = t[common..].to_vec();
                if rest.is_empty() {
                    Value::Array(vec![json!({"role": "assistant", "content": completion_text})])
                } else {
                    Value::Array(rest)
                }
            }
            None => Value::Array(vec![json!({"role": "assistant", "content": completion_text})]),
        };
        Ok((Value::Array(prompt_turns), completion, label))
    } else {
        let prompt_text = match &prompt_field {
            Some((text, _)) => text.clone(),
            None => return Err("the row has no prompt".to_owned()),
        };
        if prompt_text.trim().is_empty() {
            return Err("the row has no prompt".to_owned());
        }
        Ok((Value::String(prompt_text), Value::String(completion_text), label))
    }
}

/// Formats one row for the output block. Returns None (with the reason in `why`) when the row
/// has no usable text for the format; the caller keeps it in the problems file.
pub fn format_row(row: &Map<String, Value>, format: &str) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    match format {
        "messages" | "chatml" | "train" => {
            let messages = messages_of(row);
            if messages.is_empty() {
                return Err("the row has no messages, instruction or text to train on".to_owned());
            }
            out.insert("messages".to_owned(), Value::Array(messages));
        }
        "alpaca" => {
            let instruction = field_text(row, &["instruction", "user"])
                .or_else(|| messages_of(row).iter().find(|m| m["role"] == "user").and_then(|m| m["content"].as_str().map(str::to_owned)))
                .ok_or("the row has no instruction for the Alpaca format")?;
            let output = field_text(row, &["output", "assistant", "response", "answer"])
                .or_else(|| messages_of(row).iter().find(|m| m["role"] == "assistant").and_then(|m| m["content"].as_str().map(str::to_owned)))
                .ok_or("the row has no output for the Alpaca format")?;
            let system = field_text(row, &["system"])
                .or_else(|| messages_of(row).iter().find(|m| m["role"] == "system").and_then(|m| m["content"].as_str().map(str::to_owned)))
                .unwrap_or_default();
            let input = field_text(row, &["input"]).unwrap_or_default();
            out.insert("instruction".to_owned(), Value::String(instruction));
            out.insert("input".to_owned(), Value::String(input));
            out.insert("output".to_owned(), Value::String(output));
            out.insert("system".to_owned(), Value::String(system));
        }
        "sharegpt" => {
            let messages = messages_of(row);
            if messages.is_empty() {
                return Err("the row has no turns for the ShareGPT format".to_owned());
            }
            let convs: Vec<Value> = messages
                .iter()
                .map(|m| {
                    let from = match m["role"].as_str() {
                        Some("user") => "human",
                        Some("assistant") => "gpt",
                        Some("system") => "system",
                        Some(other) => other,
                        None => "human",
                    };
                    json!({"from": from, "value": m["content"].clone()})
                })
                .collect();
            out.insert("conversations".to_owned(), Value::Array(convs));
        }
        "preference" => {
            let parts = preference_parts(row)?;
            out.insert("prompt".to_owned(), parts.prompt);
            out.insert("chosen".to_owned(), parts.chosen);
            out.insert("rejected".to_owned(), parts.rejected);
        }
        "feedback" => {
            let (prompt, completion, label) = feedback_parts(row)?;
            out.insert("prompt".to_owned(), prompt);
            out.insert("completion".to_owned(), completion);
            out.insert("label".to_owned(), Value::Bool(label));
        }
        "text" => {
            let text = field_text(row, &["text", "output", "assistant", "response"])
                .or_else(|| messages_of(row).iter().find(|m| m["role"] == "assistant").and_then(|m| m["content"].as_str().map(str::to_owned)))
                .ok_or("the row has no text for the plain text format")?;
            out.insert("text".to_owned(), Value::String(text));
        }
        "eval" => {
            // An eval row keeps whatever the format block asked for; default is the messages shape
            // plus the source fields a measurement needs (prompt and expected answer).
            let messages = messages_of(row);
            if messages.is_empty() {
                return Err("the row has no messages for the eval format".to_owned());
            }
            out.insert("messages".to_owned(), Value::Array(messages));
            for key in ["expected", "answer", "reference", "id", "_source"] {
                if let Some(v) = row.get(key) {
                    out.insert(key.to_owned(), v.clone());
                }
            }
        }
        other => return Err(format!("unknown output format `{other}`")),
    }
    Ok(out)
}

/// Splits one generated text into rows for a generate block with `fanout` answers per input row.
/// Structured mode parses JSON and flattens its fields into the row.
fn generated_rows(row: &Map<String, Value>, text: &str, block: &Value) -> Result<Vec<Map<String, Value>>, String> {
    let mode = str_field(block, "mode").unwrap_or("text");
    let into = str_field(block, "into").unwrap_or("assistant");
    if mode == "structured" {
        let parsed: Value = serde_json::from_str(strip_fence(text.trim())).map_err(|e| format!("the model answer is not JSON ({e}): {}", truncate(text, 120)))?;
        let Some(obj) = parsed.as_object() else {
            return Err("the structured answer is not a JSON object".to_owned());
        };
        let mut out_row = row.clone();
        for (key, value) in obj {
            out_row.insert(key.clone(), value.clone());
        }
        // `into` names where the answer goes: the parsed fields land in the row, and the into
        // field holds the full JSON text unless the answer itself carries that field.
        if !obj.contains_key(into) {
            out_row.insert(into.to_owned(), Value::String(text.trim().to_owned()));
        }
        return Ok(vec![out_row]);
    }
    let parts: Vec<&str> = if text.contains("\n\n") {
        text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).collect()
    } else {
        vec![text.trim()]
    };
    let fanout = block.get("fanout").and_then(Value::as_u64).unwrap_or(1) as usize;
    let mut out = Vec::new();
    for (i, part) in parts.iter().enumerate().take(fanout.max(1)) {
        let mut generated = row.clone();
        generated.insert(into.to_owned(), Value::String((*part).to_owned()));
        if fanout > 1 {
            generated.insert("_index".to_owned(), json!(i));
        }
        out.push(generated);
    }
    if out.is_empty() {
        out.push({
            let mut generated = row.clone();
            generated.insert(into.to_owned(), Value::String(text.trim().to_owned()));
            generated
        });
    }
    Ok(out)
}

fn strip_fence(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        return rest.trim_end_matches('`').trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        return rest.trim_end_matches('`').trim();
    }
    trimmed
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let cut: String = text.chars().take(max).collect();
    format!("{cut}…")
}

// ---------------------------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------------------------

/// Options of one run.
pub struct RunOptions {
    /// Row limit for a test run (`None`: all rows). A test run writes to a scratch file only.
    pub limit: Option<u64>,
    /// Resume: rows already in the generation cache of this directory are not generated again.
    pub resume_dir: Option<PathBuf>,
    /// Cooperative cancel flag (the server job sets it; the CLI sets it on Ctrl-C).
    pub cancelled: std::sync::Arc<AtomicBool>,
    pub on_progress: Box<dyn FnMut(&Progress) + Send>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl RunOptions {
    pub fn new() -> Self {
        Self { limit: None, resume_dir: None, cancelled: std::sync::Arc::new(AtomicBool::new(false)), on_progress: Box::new(|_| {}) }
    }
}

/// Runs a recipe into `work_dir` (its `out.jsonl.tmp`, `eval.jsonl.tmp` and `problems.jsonl`
/// live there until [`RunOutcome`] is handed over). The final file under its real name is
/// written by [`publish`]; a cancelled run therefore leaves nothing under the final name.
pub fn run(recipe: &Value, host: &dyn Host, work_dir: &Path, opts: &mut RunOptions) -> Result<RunOutcome, String> {
    let report = check(recipe);
    if !report.ok {
        let first = &report.issues[0];
        let at = first.block.as_deref().map(|b| format!(" in block `{b}`")).unwrap_or_default();
        return Err(format!("the recipe does not check{at}: {}", first.message));
    }
    std::fs::create_dir_all(work_dir).map_err(|e| e.to_string())?;
    let scratch = work_dir.join("blocks");
    std::fs::create_dir_all(&scratch).map_err(|e| e.to_string())?;

    let blocks = recipe.get("blocks").and_then(Value::as_array).cloned().unwrap_or_default();
    let output_block = blocks.iter().find(|b| b.get("kind").and_then(Value::as_str) == Some("output")).cloned();
    let output_format = output_block
        .as_ref()
        .and_then(|b| b.get("format").and_then(Value::as_str))
        .unwrap_or("messages")
        .to_owned();
    let split_block = blocks.iter().find(|b| b.get("kind").and_then(Value::as_str) == Some("split")).cloned();
    let limit = opts.limit;

    let mut problems = Sink::new(work_dir.join("problems.jsonl"))?;
    let mut train = Sink::new(work_dir.join("out.jsonl.tmp"))?;
    let mut eval_sink: Option<Sink> = if split_block.is_some() { Some(Sink::new(work_dir.join("eval.jsonl.tmp"))?) } else { None };
    let mut problem_count: u64 = 0;
    let mut train_count: u64 = 0;
    let mut eval_count: u64 = 0;
    let mut cancelled = false;

    let mut previous: HashMap<String, PathBuf> = HashMap::new();
    let mut counts: Vec<Value> = Vec::new();
    let mut current_path: Option<PathBuf> = None;
    let mut last_block_id = String::new();

    for (index, block) in blocks.iter().enumerate() {
        if opts.cancelled.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let id = block_id(block, index);
        let kind = block.get("kind").and_then(Value::as_str).unwrap_or_default().to_owned();
        last_block_id = id.clone();

        if kind == "output" {
            // The output block reads the previous stream and formats every row.
            let rows = match current_path.clone() {
                Some(p) => RowStream::from_file(&p)?,
                None => RowStream::from_bytes(Vec::new()),
            };
            let mut done = 0u64;
            let output_total = current_path.as_ref().and_then(|p| count_lines(p).ok());
            let mut output_progress_at = std::time::Instant::now();
            for row in rows {
                if opts.cancelled.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                let row = match row {
                    Ok(r) => r,
                    Err(e) => {
                        problems.write_row(&problem_row(&Map::new(), &id, &e))?;
                        problem_count += 1;
                        continue;
                    }
                };
                if let Some(w) = limit {
                    if train_count + eval_count >= w {
                        break;
                    }
                }
                let formatted = format_row(&row, &output_format);
                match formatted {
                    Ok(formatted) => {
                        // The split block marked its rows _eval/_train before the shuffle order was
                        // written; route on the mark before format_row drops the source fields.
                        let to_eval = row.get("_eval").and_then(Value::as_bool) == Some(true);
                        let cleaned = strip_marks_internal(&formatted);
                        if to_eval {
                            if let Some(ev) = eval_sink.as_mut() {
                                ev.write_row(&cleaned)?;
                                eval_count += 1;
                            } else {
                                train.write_row(&cleaned)?;
                                train_count += 1;
                            }
                        } else {
                            train.write_row(&cleaned)?;
                            train_count += 1;
                        }
                    }
                    Err(reason) => {
                        problems.write_row(&problem_row(&row, &id, &reason))?;
                        problem_count += 1;
                    }
                }
                done += 1;
                if done % 500 == 0 || output_progress_at.elapsed() >= std::time::Duration::from_millis(500) {
                    (opts.on_progress)(&Progress { block: id.clone(), kind: kind.clone(), done, total: output_total, kept: train_count, problems: problem_count });
                    output_progress_at = std::time::Instant::now();
                }
            }
            (opts.on_progress)(&Progress { block: id.clone(), kind: kind.clone(), done, total: output_total, kept: train_count, problems: problem_count });
            counts.push(json!({"block": id, "kind": kind, "rows": done, "train": train_count, "eval": eval_count, "problems": problem_count}));
            continue;
        }

        let is_generate = matches!(kind.as_str(), "generate" | "score");
        let out_path = scratch.join(format!("{id}.jsonl"));
        let mut out = Sink::new(out_path.clone())?;
        let mut done = 0u64;
        let mut kept = 0u64;
        let block_total_rows = block_total(block, &previous);
        let stream = source_rows(block, &id, host, &scratch, &previous)?;
        if is_generate {
            run_generate_block(stream, block, &id, recipe, index, host, &scratch, work_dir, &mut out, &mut problems, &mut kept, &mut problem_count, &mut done, opts, block_total_rows)?;
            // Fall through to the shared shuffle/spool bookkeeping below via `continue`-style:
            // generate blocks never shuffle/split, so record counts and move on.
            out.finish()?;
            previous.insert(id.clone(), out_path.clone());
            current_path = Some(previous[&id].clone());
            counts.push(json!({"block": id, "kind": kind, "rows": done, "kept": kept, "problems": problem_count}));
            (opts.on_progress)(&Progress { block: id.clone(), kind: kind.clone(), done, total: block_total_rows, kept, problems: problem_count });
            if cancelled {
                break;
            }
            continue;
        }

        let mut last_progress_at = std::time::Instant::now();
        // One rule list, one DupState and one kept-text spool per rule, built ONCE before the
        // row loop: a `where` expression becomes rule 0 here (not per row), so its state, its
        // spool and every duplicate rule's index survive the whole block. Spool files are
        // created with `?`: a spool that cannot be created fails the run instead of silently
        // losing the rows a duplicate check needs. Positions in rule r's index are exactly
        // the rows appended to rule r's spool, in that rule's insert order.
        let filter_rules: Vec<Value> = if matches!(kind.as_str(), "filter" | "check") {
            let mut rules = block_rules(block);
            if let Some(expr) = str_field(block, "where") {
                rules.insert(0, json!({"type": "expr", "expr": expr}));
            }
            rules
        } else {
            Vec::new()
        };
        let mut dup_states: Vec<DupState> = (0..filter_rules.len()).map(|_| DupState::new()).collect();
        let mut kept_spools: Vec<KeptSpool> = Vec::with_capacity(filter_rules.len());
        for (rule_pos, rule) in filter_rules.iter().enumerate() {
            // Every duplicate rule gets a spool in its insert order (exact and near alike):
            // a later rule's kept texts must never be served to an earlier rule, and a
            // spool that cannot be created fails the run instead of losing the texts.
            if rule.get("type").and_then(Value::as_str) == Some("duplicate") {
                let path = scratch.join(format!("{id}.kept{rule_pos}.jsonl"));
                let file = std::fs::File::create(&path).map_err(|e| format!("cannot create the kept-row spool {} for a duplicate check: {e}", path.display()))?;
                kept_spools.push(KeptSpool { path, offsets: Vec::new(), pos: 0, writer: Some(BufWriter::with_capacity(1 << 16, file)) });
            } else {
                kept_spools.push(KeptSpool { path: scratch.join(format!("{id}.kept{rule_pos}.jsonl")), offsets: Vec::new(), pos: 0, writer: None });
            }
        }
        let mut spool_offsets: Vec<u64> = Vec::new();
        let mut spool_pos: u64 = 0;
        let mut spool_writer: Option<BufWriter<std::fs::File>> = if matches!(kind.as_str(), "shuffle" | "split") {
            std::fs::create_dir_all(&scratch).ok().and_then(|()| std::fs::File::create(scratch.join(format!("{id}.spool.jsonl"))).ok()).map(|f| BufWriter::with_capacity(1 << 16, f))
        } else {
            None
        };
        let write_spool_row = |writer: &mut Option<BufWriter<std::fs::File>>, pos: &mut u64, row: &Map<String, Value>| -> Result<u64, String> {
            // A shuffle/split spool that cannot be written fails the run: rows must never
            // vanish behind a silently ignored write error.
            let offset = *pos;
            let w = writer.as_mut().ok_or_else(|| "the shuffle/split spool is not open".to_owned())?;
            let line = serde_json::to_string(&Value::Object(row.clone())).map_err(|e| e.to_string())?;
            w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
            *pos += line.len() as u64 + 1;
            Ok(offset)
        };

        for row in stream {
            if opts.cancelled.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let row = match row {
                Ok(r) => r,
                Err(e) => {
                    problems.write_row(&problem_row(&Map::new(), &id, &e))?;
                    problem_count += 1;
                    continue;
                }
            };
            done += 1;
            if let Some(w) = limit {
                if done > w && kind != "output" {
                    // A test run stops at the limit; the output block then formats those rows.
                    if !matches!(kind.as_str(), "generate" | "score") {
                        break;
                    }
                }
            }
            match kind.as_str() {
                "file" | "hub" | "web" | "inline" | "rows" => {
                    out.write_row(&row)?;
                    kept += 1;
                }
                "template" => {
                    let mut templated = row.clone();
                    if let Some(fields) = block.get("fields").and_then(Value::as_object) {
                        let mut failed: Option<String> = None;
                        for (name, spec) in fields {
                            match spec {
                                Value::String(template) => match render(template, &row) {
                                    Ok(text) => {
                                        templated.insert(name.clone(), Value::String(text));
                                    }
                                    Err(e) => {
                                        failed = Some(format!("field `{name}`: {e}"));
                                        break;
                                    }
                                },
                                _ => {
                                    templated.insert(name.clone(), spec.clone());
                                }
                            }
                        }
                        if let Some(reason) = failed {
                            problems.write_row(&problem_row(&row, &id, &reason))?;
                            problem_count += 1;
                            continue;
                        }
                    }
                    if block.get("drop").and_then(Value::as_array).is_some() {
                        if let Some(drop_fields) = block.get("drop").and_then(Value::as_array) {
                            for f in drop_fields {
                                if let Some(name) = f.as_str() {
                                    templated.remove(name);
                                }
                            }
                        }
                    }
                    out.write_row(&templated)?;
                    kept += 1;
                }
                "filter" | "check" => {
                    if filter_rules.is_empty() {
                        out.write_row(&row)?;
                        kept += 1;
                    } else {
                        // The verify closure reads the kept text of rule `ri` from rule ri's
                        // own spool at the candidate's position (point 3: never by field name).
                        // A spool read/open failure is an error of the run: apply_rule turns
                        // it into RuleOutcome::Failed, and the match below ends the run with it.
                        let mut verify = |ri: usize, current: &str, candidate: &str| -> Result<Option<f64>, String> {
                            let pos: usize = candidate.parse().map_err(|_| "bad candidate position".to_owned())?;
                            let field = filter_rules[ri].get("field").and_then(Value::as_str).unwrap_or("").to_owned();
                            let spool = &mut kept_spools[ri];
                            if let Some(w) = spool.writer.as_mut() {
                                w.flush().map_err(|e| format!("cannot flush the kept-row spool {}: {e}", spool.path.display()))?;
                            }
                            let off = *spool.offsets.get(pos).ok_or_else(|| format!("candidate row {pos} has no kept text in rule {ri} ({} texts spooled)", spool.offsets.len()))?;
                            let kept_row = read_spool_row(&spool.path, off)?;
                            let kept_text = row_text(&kept_row, &field);
                            Ok(Some(shingle_jaccard(&shingle_hashes(current), &shingle_hashes(&kept_text))))
                        };
                        let outcome = apply_rules(&filter_rules, &row, &mut dup_states, &mut verify);
                        // Every duplicate rule that inserted this row owes its spool one line,
                        // whatever the final verdict: positions stay aligned with the index.
                        // A write error here fails the run, never a silent gap in the spool.
                        for (ri, state) in dup_states.iter_mut().enumerate() {
                            if state.spool_pending {
                                state.spool_pending = false;
                                let spool = &mut kept_spools[ri];
                                let line = serde_json::to_string(&Value::Object(row.clone())).map_err(|e| e.to_string())?;
                                let w = spool.writer.as_mut().ok_or_else(|| format!("the kept-row spool {} is not open", spool.path.display()))?;
                                // The offset of this line is the byte position BEFORE it is
                                // written; `pos` then advances by the bytes actually written
                                // (the serialized line plus its newline). Advancing by
                                // anything else shifts every later offset, and verification
                                // then compares a row with its neighbour instead of with the
                                // candidate (measured: 200 of 400 rows wrongly removed).
                                spool.offsets.push(spool.pos);
                                w.write_all(line.as_bytes()).map_err(|e| format!("cannot write to the kept-row spool {}: {e}", spool.path.display()))?;
                                w.write_all(b"\n").map_err(|e| format!("cannot write to the kept-row spool {}: {e}", spool.path.display()))?;
                                spool.pos += line.len() as u64 + 1;
                            }
                        }
                        match outcome {
                            RuleOutcome::Kept => {
                                out.write_row(&row)?;
                                kept += 1;
                            }
                            RuleOutcome::Rejected(reason) => {
                                problems.write_row(&problem_row(&row, &id, &reason))?;
                                problem_count += 1;
                            }
                            RuleOutcome::Failed(reason) => {
                                return Err(format!("block `{id}` failed while checking a row: {reason}"));
                            }
                        }
                    }
                }
                "sample" => {
                    // Deterministic: hash of (seed, block position) below a threshold, or a limit.
                    let keep = if let Some(n) = block.get("limit").and_then(Value::as_u64) {
                        kept < n
                    } else if let Some(f) = block.get("fraction").and_then(Value::as_f64) {
                        let seed = block_seed(recipe, block, index);
                        let mut h = seed ^ done.wrapping_mul(STREAM_STEP);
                        let r = (splitmix(&mut h) % 1_000_000) as f64 / 1_000_000.0;
                        r < f.clamp(0.0, 1.0)
                    } else {
                        true
                    };
                    if keep {
                        out.write_row(&row)?;
                        kept += 1;
                    }
                }
                "shuffle" | "split" => {
                    // Rows go to the block spool with their byte offsets kept (8 bytes per row);
                    // the reorder pass after the loop reads by position instead of buffering.
                    spool_offsets.push(write_spool_row(&mut spool_writer, &mut spool_pos, &row)?);
                }
                _ => {
                    problems.write_row(&problem_row(&row, &id, &format!("unknown block kind `{kind}`")))?;
                    problem_count += 1;
                }
            }
            if done % 500 == 0 || last_progress_at.elapsed() >= std::time::Duration::from_millis(500) {
                (opts.on_progress)(&Progress { block: id.clone(), kind: kind.clone(), done, total: block_total_rows, kept, problems: problem_count });
                last_progress_at = std::time::Instant::now();
            }
        }

        if kind == "shuffle" || kind == "split" {
            let seed = block_seed(recipe, block, index);
            let order = shuffle_positions(spool_offsets.len(), seed);
            let eval_fraction = if kind == "split" {
                block
                    .get("eval_fraction")
                    .and_then(Value::as_f64)
                    .map(|f| f.clamp(0.0, 1.0))
                    .or_else(|| {
                        block.get("eval").and_then(Value::as_u64).map(|n| {
                            if spool_offsets.is_empty() {
                                0.0
                            } else {
                                n as f64 / spool_offsets.len() as f64
                            }
                        })
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let eval_n = (spool_offsets.len() as f64 * eval_fraction).round() as usize;
            if let Some(mut spool) = spool_writer.take() {
                spool.flush().map_err(|e| e.to_string())?;
                drop(spool);
            }
            let spool_path = scratch.join(format!("{id}.spool.jsonl"));
            for (position, &src) in order.iter().enumerate() {
                if opts.cancelled.load(Ordering::Relaxed) {
                    cancelled = true;
                    break;
                }
                let mut row = read_spool_row(&spool_path, spool_offsets[src])?;
                if kind == "split" {
                    row.insert(if position < eval_n { "_eval".to_owned() } else { "_train".to_owned() }, Value::Bool(true));
                }
                out.write_row(&row)?;
                kept += 1;
            }
        }
        out.finish()?;
        previous.insert(id.clone(), out_path);
        current_path = Some(previous[&id].clone());
        counts.push(json!({"block": id, "kind": kind, "rows": done, "kept": kept, "problems": problem_count}));
        (opts.on_progress)(&Progress { block: id.clone(), kind: kind.clone(), done, total: block_total_rows, kept, problems: problem_count });
        if cancelled {
            break;
        }
    }

    let _ = last_block_id;
    train.finish()?;
    if let Some(ev) = eval_sink {
        ev.finish()?;
    }
    problems.finish()?;

    let (rows, eval_rows) = (train_count, eval_count);

    let manifest = json!({
        "recipe": recipe.get("name").and_then(Value::as_str).unwrap_or(""),
        "format": output_format,
        "rows": rows,
        "eval_rows": eval_rows,
        "problems": problem_count,
        "cancelled": cancelled,
        "blocks": counts,
        "external": plan(recipe),
        "finished_ms": now_ms(),
    });
    let manifest_path = work_dir.join("manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

    Ok(RunOutcome {
        output_path: work_dir.join("out.jsonl.tmp"),
        eval_path: if split_block.is_some() { Some(work_dir.join("eval.jsonl.tmp")) } else { None },
        problems_path: work_dir.join("problems.jsonl"),
        manifest_path,
        rows,
        problems: problem_count,
        cancelled,
        error: if cancelled { Some("cancelled".to_owned()) } else { None },
        counts,
    })
}

fn strip_marks_internal(row: &Map<String, Value>) -> Map<String, Value> {
    let mut out = row.clone();
    out.remove("_eval");
    out.remove("_train");
    out.remove("_prompt");
    out.remove("_index");
    out
}

fn block_rules(block: &Value) -> Vec<Value> {
    block
        .get("rules")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| block.get("checks").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

fn row_key(row: &Map<String, Value>, index: u64) -> String {
    let prompt = row.get("_prompt").and_then(Value::as_str).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(index.to_le_bytes());
    hasher.update(b"\0");
    hasher.update(prompt.as_bytes());
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn apply_generated_all(row: &mut Map<String, Value>, text: &str, block: &Value, id: &str) -> Result<Vec<Map<String, Value>>, String> {
    let kind = block.get("kind").and_then(Value::as_str).unwrap_or_default();
    if kind == "score" {
        let into = str_field(block, "into").unwrap_or("score");
        let value: f64 = text.trim().parse().map_err(|_| format!("block `{id}`: the model answer is not a number: {}", truncate(text, 80)))?;
        let mut scored = row.clone();
        scored.insert(into.to_owned(), json!(value));
        return Ok(vec![scored]);
    }
    generated_rows(row, text, block).map_err(|e| format!("block `{id}`: {e}"))
}

/// State of one generate/score block. `finished` is the reorder buffer: rows that finished
/// out of order wait here for their predecessors. Its size is bounded (see `window` in
/// `run_generate_block`): the prompt source stops pulling new rows while the buffer holds
/// `limit` rows, so a single slow row can never accumulate a million finished answers in
/// memory. `first_error` keeps the first failure of the block (a write error, a lost row,
/// a cache error): generation stops asking for new rows and the run returns that error.
struct GenState {
    cache: HashMap<String, String>,
    finished: std::collections::BTreeMap<u64, Result<String, String>>,
    next_write: u64,
    /// The cache file, opened once for the whole block and written per finished row, so a
    /// kill loses only the rows still in flight. `None` when caching is off.
    cache_writer: Option<BufWriter<std::fs::File>>,
    rows: std::collections::HashMap<u64, Map<String, Value>>,
    first_error: Option<String>,
}

impl GenState {
    fn new(log_path: Option<PathBuf>) -> Result<Self, String> {
        let cache_writer = match &log_path {
            Some(path) => {
                let file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("cannot open the generation cache {}: {e}", path.display()))?;
                Some(BufWriter::with_capacity(1 << 16, file))
            }
            None => None,
        };
        Ok(Self { cache: HashMap::new(), finished: std::collections::BTreeMap::new(), next_write: 0, cache_writer, rows: std::collections::HashMap::new(), first_error: None })
    }

    /// Records the first failure of the block; later ones do not replace it.
    fn note_error(&mut self, msg: String) {
        if self.first_error.is_none() {
            self.first_error = Some(msg);
        }
    }

    /// Rows finished but not yet written (the reorder buffer), read as a plain number so the
    /// prompt source can stop pulling while the buffer is full.
    fn buffered(&self) -> u64 {
        self.finished.len() as u64
    }

    /// Writes one cache line for a finished row. The first write error is kept in
    /// `first_error` and stops further asks; it is never swallowed.
    fn write_cache_line(&mut self, block: &str, index: u64, text: &str) {
        let Some(row) = self.rows.get(&index).cloned() else {
            self.note_error(format!("block `{block}` row {index}: the source row is gone before its answer could be cached"));
            return;
        };
        let key = row_key(&row, index);
        self.cache.insert(key.clone(), text.to_owned());
        if let Some(w) = self.cache_writer.as_mut() {
            let line = format!("{}\n", json!({"block": block, "key": key, "text": text}));
            if let Err(e) = w.write_all(line.as_bytes()).and_then(|()| w.flush()) {
                self.note_error(format!("cannot write the generation cache for block `{block}` row {index}: {e}"));
            }
        }
    }
    fn load_cache(&mut self, dir: &Path, block: &str) {
        let cache_path = dir.join("gen-cache.jsonl");
        if let Ok(text) = std::fs::read_to_string(&cache_path) {
            for line in text.lines() {
                if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(line) {
                    if m.get("block").and_then(Value::as_str) == Some(block) {
                        if let (Some(key), Some(text)) = (m.get("key").and_then(Value::as_str), m.get("text").and_then(Value::as_str)) {
                            self.cache.insert(key.to_owned(), text.to_owned());
                        }
                    }
                }
            }
        }
    }

}

#[allow(clippy::too_many_arguments)]
/// Drives one generate/score block as a true refill stream: `next_prompt` pulls the next
/// source row on demand (rendering, the row limit and the cache check happen there), the
/// generator keeps `concurrency` requests in flight and refills as each finishes, and
/// `on_row` writes the cache line per finished row (through the one cache writer opened
/// here) and the ordered output.
///
/// Index accounting (point 1): an index is handed out ONLY after the row rendered and
/// passed the limit, so every handed-out index ends in `finished` (cached, answered,
/// failed, or cancelled). A row that cannot be rendered is a problem row and never takes
/// an index. After the stream ends, `finished` and `rows` must be empty; leftovers (a
/// generator that dropped a row) end the run with an error naming the count.
///
/// Bounded reorder (point 10): rows finished out of order wait in `finished` behind the
/// slowest earlier row. The prompt source stops pulling new rows while that buffer holds
/// `window` rows (64 times the concurrency, at least 64), so the waiting rows stay bounded
/// no matter how many fast rows follow one slow row.
///
/// Progress (point 7): by time, about twice a second while the block runs, reported through
/// `on_progress` (the same callback the jobs page reads) with done, total when the input
/// size is known, kept and problems; `done` never goes backwards.
fn run_generate_block(
    mut stream: RowStream,
    block: &Value,
    id: &str,
    recipe: &Value,
    block_index: usize,
    host: &dyn Host,
    _scratch: &Path,
    work_dir: &Path,
    out: &mut Sink,
    problems: &mut Sink,
    kept: &mut u64,
    problem_count: &mut u64,
    done: &mut u64,
    opts: &mut RunOptions,
    total: Option<u64>,
) -> Result<(), String> {
    use std::cell::RefCell;
    let generator = host.generator(block).map_err(|e| format!("block `{id}`: {e}"))?;
    let base_seed = block_seed(recipe, block, block_index);
    let concurrency = block.get("concurrency").and_then(Value::as_u64).unwrap_or(4).clamp(1, 64) as usize;
    let window: u64 = ((concurrency as u64) * 64).max(64);
    let template = str_field(block, "prompt").or_else(|| str_field(block, "template")).unwrap_or("").to_owned();
    let block_kind = block.get("kind").and_then(Value::as_str).unwrap_or_default().to_owned();
    let mut state = GenState::new(Some(work_dir.join("gen-cache.jsonl")))?;
    if let Some(dir) = &opts.resume_dir {
        state.load_cache(dir, id);
    }
    let limit = opts.limit;
    let cancelled_flag = opts.cancelled.clone();
    // Shared mutable driver state for the two closures: the generator pulls prompts through
    // next_prompt and reports finishes through on_row; both paths write ordered output
    // through the same sinks, serialized by RefCell (generation callbacks never overlap).
    struct Drive {
        state: GenState,
        /// Index of the next row to hand out; only rows that rendered and passed the limit
        /// receive one, in input order.
        next_index: u64,
        /// Rows that could not be read or rendered: they take no index but are done as well.
        skipped: u64,
        stream_exhausted: bool,
        last_progress: std::time::Instant,
    }
    impl Drive {
        /// Rows that are finished: written or rejected, waiting behind a slower row, or skipped before a
        /// prompt existed. Every row counts once, whatever became of it.
        fn answered(&self) -> u64 {
            self.state.next_write + self.state.finished.len() as u64 + self.skipped
        }
    }
    let drive = RefCell::new(Drive { state, next_index: 0, skipped: 0, stream_exhausted: false, last_progress: std::time::Instant::now() });
    let out_ref = RefCell::new(out);
    let problems_ref = RefCell::new(problems);
    let kept_ref = RefCell::new(kept);
    let problems_count_ref = RefCell::new(problem_count);
    let block_id = id.to_owned();
    // Time-based progress (about twice a second). `done` counts finished rows, each once, so
    // it only grows and never passes the total.
    let report_progress = |drive: &RefCell<Drive>, kept_ref: &RefCell<&mut u64>, problems_count_ref: &RefCell<&mut u64>, cb: &mut (dyn FnMut(&Progress) + Send)| {
        let mut d = drive.borrow_mut();
        if d.last_progress.elapsed() < std::time::Duration::from_millis(500) {
            return;
        }
        d.last_progress = std::time::Instant::now();
        let done_now = d.answered();
        drop(d);
        cb(&Progress { block: block_id.clone(), kind: block_kind.clone(), done: done_now, total, kept: **kept_ref.borrow(), problems: **problems_count_ref.borrow() });
    };
    let next_prompt = |drive: &RefCell<Drive>, stream: &mut RowStream, out_ref: &RefCell<&mut Sink>, problems_ref: &RefCell<&mut Sink>, kept_ref: &RefCell<&mut u64>, problems_count_ref: &RefCell<&mut u64>, cb: &mut (dyn FnMut(&Progress) + Send)| -> Option<(u64, Map<String, Value>)> {
        loop {
            {
                let d = drive.borrow();
                if d.state.first_error.is_some() || d.stream_exhausted {
                    return None;
                }
                if cancelled_flag.load(Ordering::Relaxed) {
                    return None;
                }
                if d.state.buffered() >= window {
                    // Reorder buffer full: hand out nothing now. The generator asks again
                    // after the next finish, and the slow predecessor settles by then.
                    return None;
                }
                if let Some(w) = limit {
                    if d.next_index >= w {
                        return None;
                    }
                }
            }
            report_progress(drive, kept_ref, problems_count_ref, cb);
            let row = match stream.next() {
                Some(r) => r,
                None => {
                    drive.borrow_mut().stream_exhausted = true;
                    return None;
                }
            };
            let row = match row {
                Ok(r) => r,
                Err(e) => {
                    // A row that cannot even be read: a problem row. It takes no index, so
                    // the ordered output behind it is never blocked. A problems write error
                    // is a run failure (kept, checked at the end; asks stop at once).
                    let mut d = drive.borrow_mut();
                    if let Err(we) = problems_ref.borrow_mut().write_row(&problem_row(&Map::new(), id, &e)) {
                        d.state.note_error(format!("cannot write to the problems file: {we}"));
                        return None;
                    }
                    if d.state.first_error.is_some() {
                        return None;
                    }
                    **problems_count_ref.borrow_mut() += 1;
                    d.skipped += 1;
                    drop(d);
                    report_progress(drive, kept_ref, problems_count_ref, cb);
                    continue;
                }
            };
            // Render BEFORE any index is given out (point 1): a row whose prompt cannot be
            // rendered is a problem row and takes no index, so rows behind it are written.
            let prompt = match render(&template, &row) {
                Ok(p) => p,
                Err(e) => {
                    let mut d = drive.borrow_mut();
                    if let Err(we) = problems_ref.borrow_mut().write_row(&problem_row(&row, id, &e)) {
                        d.state.note_error(format!("cannot write to the problems file: {we}"));
                        return None;
                    }
                    if d.state.first_error.is_some() {
                        return None;
                    }
                    **problems_count_ref.borrow_mut() += 1;
                    d.skipped += 1;
                    drop(d);
                    report_progress(drive, kept_ref, problems_count_ref, cb);
                    continue;
                }
            };
            let mut prepared = row.clone();
            prepared.insert("_prompt".to_owned(), Value::String(prompt));
            let index = {
                let mut d = drive.borrow_mut();
                let i = d.next_index;
                d.next_index += 1;
                prepared.insert("_index".to_owned(), json!(i));
                i
            };
            let key = row_key(&prepared, index);
            {
                let mut d = drive.borrow_mut();
                if let Some(cached) = d.state.cache.get(&key).cloned() {
                    d.state.finished.insert(index, Ok(cached));
                    d.state.rows.insert(index, prepared);
                    if let Err(we) = write_finished(&mut d.state, id, block, &mut out_ref.borrow_mut(), &mut problems_ref.borrow_mut(), &mut kept_ref.borrow_mut(), &mut problems_count_ref.borrow_mut()) {
                        d.state.note_error(format!("cannot write the output of block `{id}`: {we}"));
                        return None;
                    }
                    drop(d);
                    report_progress(drive, kept_ref, problems_count_ref, cb);
                    continue;
                }
            }
            let mut prompt_row = Map::new();
            prompt_row.insert("prompt".to_owned(), Value::String(prepared.get("_prompt").and_then(Value::as_str).unwrap_or_default().to_owned()));
            let seed = prepared
                .get("seed")
                .and_then(Value::as_u64)
                .map(|seed| seed.wrapping_add(index.wrapping_mul(STREAM_STEP)))
                .unwrap_or_else(|| base_seed.wrapping_add(index.wrapping_mul(STREAM_STEP)));
            prompt_row.insert("seed".to_owned(), json!(seed));
            drive.borrow_mut().state.rows.insert(index, prepared);
            return Some((index, prompt_row));
        }
    };
    // The progress callback is shared through a RefCell so the two generation closures can
    // both report without holding `opts` twice at once; the borrows never overlap because
    // the generator calls one callback at a time.
    let progress_cb = RefCell::new(&mut *opts.on_progress);
    let mut on_row = |index: u64, reply: Result<String, String>| {
        let mut d = drive.borrow_mut();
        if d.state.first_error.is_some() {
            return;
        }
        if let Ok(text) = &reply {
            d.state.write_cache_line(id, index, text);
            if d.state.first_error.is_some() {
                return;
            }
        }
        d.state.finished.insert(index, reply);
        if let Err(we) = write_finished(&mut d.state, id, block, &mut out_ref.borrow_mut(), &mut problems_ref.borrow_mut(), &mut kept_ref.borrow_mut(), &mut problems_count_ref.borrow_mut()) {
            d.state.note_error(format!("cannot write the output of block `{id}`: {we}"));
            return;
        }
        drop(d);
        report_progress(&drive, &kept_ref, &problems_count_ref, &mut *progress_cb.borrow_mut());
    };
    generator.generate_stream(
        &mut || next_prompt(&drive, &mut stream, &out_ref, &problems_ref, &kept_ref, &problems_count_ref, &mut *progress_cb.borrow_mut()),
        concurrency,
        &cancelled_flag,
        &mut on_row,
    );
    let mut d = drive.into_inner();
    let cancelled = cancelled_flag.load(Ordering::Relaxed);
    if let Err(we) = write_finished(&mut d.state, id, block, &mut out_ref.borrow_mut(), &mut problems_ref.borrow_mut(), &mut kept_ref.borrow_mut(), &mut problems_count_ref.borrow_mut()) {
        d.state.note_error(format!("cannot write the output of block `{id}`: {we}"));
    }
    if let Some(err) = d.state.first_error.clone() {
        return Err(format!("block `{id}` failed: {err}"));
    }
    if !cancelled {
        let lost = d.state.finished.len() + d.state.rows.len();
        if lost > 0 {
            return Err(format!("block `{id}` lost {lost} rows: every row handed to the generator must finish, be answered, or fail; {} finished rows and {} source rows were left over", d.state.finished.len(), d.state.rows.len()));
        }
    }
    *done = d.answered();
    // One last progress report in all cases, so receivers see the final numbers.
    (opts.on_progress)(&Progress { block: block_id.clone(), kind: block_kind.clone(), done: *done, total, kept: **kept_ref.borrow(), problems: **problems_count_ref.borrow() });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
/// Writes every finished row that is next in input order. A "cancelled" reply puts the row
/// back and stops: cancelled rows stay unanswered for a resume and are not problems. A
/// missing source row is a lost row: the caller checks `finished`/`rows` for leftovers and
/// ends the run with an error instead of silently skipping the index.
fn write_finished(
    state: &mut GenState,
    id: &str,
    block: &Value,
    out: &mut Sink,
    problems: &mut Sink,
    kept: &mut u64,
    problem_count: &mut u64,
) -> Result<(), String> {
    while let Some(reply) = state.finished.remove(&state.next_write) {
        let index = state.next_write;
        state.next_write += 1;
        let Some(row) = state.rows.remove(&index) else {
            state.finished.insert(index, reply);
            state.note_error(format!("block `{id}` row {index} finished without its source row: the row is lost"));
            break;
        };
        match reply {
            Ok(text) => match apply_generated_all(&mut row.clone(), &text, block, id) {
                Ok(rows) => {
                    for r in rows {
                        out.write_row(&r)?;
                        *kept += 1;
                    }
                }
                Err(reason) => {
                    problems.write_row(&problem_row(&row, id, &reason))?;
                    *problem_count += 1;
                }
            },
            Err(reason) => {
                if reason == "cancelled" {
                    // Cancelled rows are not failures: they stay unanswered for a resume and
                    // are not written to the problems file (review point 6).
                    state.next_write -= 1;
                    state.finished.insert(index, Err(reason));
                    break;
                }
                problems.write_row(&problem_row(&row, id, &reason))?;
                *problem_count += 1;
            }
        }
    }
    Ok(())
}

/// The problems file that belongs to a published output: `NAME.problems.jsonl` next to
/// `final_path` (same folder, same stem). It exists only when the run had problems; it is
/// written by `publish` from the run directory and printed by the CLI, so the path a user
/// reads is the file that holds the rejected rows and their reasons.
pub fn problems_final_path(final_path: &Path) -> PathBuf {
    match final_path.file_stem().and_then(|s| s.to_str()) {
        Some(stem) => final_path.with_file_name(format!("{stem}.problems.jsonl")),
        None => final_path.with_extension("problems.jsonl"),
    }
}

/// Publishes a finished run: renames `out.jsonl.tmp` to the final name next to it. A cancelled
/// or failed run never reaches the rename, so no file appears under the final name. When the
/// run had problems, the problems file is moved beside the output as `NAME.problems.jsonl`
/// (an existing file of that name is replaced, like `--overwrite` replaces the output);
/// with no problems no problems file is published. Returns the published problems path, or
/// None when there were no problems.
pub fn publish(outcome: &RunOutcome, final_path: &Path) -> Result<Option<PathBuf>, String> {
    if outcome.cancelled || outcome.error.is_some() {
        return Err("the run did not finish; nothing was published".to_owned());
    }
    if let Some(parent) = final_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::rename(&outcome.output_path, final_path).map_err(|e| format!("cannot publish {}: {e}", final_path.display()))?;
    if let (Some(eval_tmp), Some(eval_final)) = (&outcome.eval_path, eval_final_path(final_path)) {
        std::fs::rename(eval_tmp, &eval_final).map_err(|e| format!("cannot publish the eval file {}: {e}", eval_final.display()))?;
    }
    if outcome.problems > 0 && outcome.problems_path.exists() {
        let dest = problems_final_path(final_path);
        let _ = std::fs::remove_file(&dest);
        std::fs::rename(&outcome.problems_path, &dest).map_err(|e| format!("cannot publish the problems file {}: {e}", dest.display()))?;
        return Ok(Some(dest));
    }
    Ok(None)
}

fn eval_final_path(final_path: &Path) -> Option<PathBuf> {
    let stem = final_path.file_stem()?.to_str()?;
    Some(final_path.with_file_name(format!("{stem}-eval.jsonl")))
}

/// Moves a finished run's output to `final_path` (used by the CLI and the server job).
/// See [`publish`] for the problems file beside the output.
pub fn finish(outcome: &RunOutcome, final_path: &Path) -> Result<Option<PathBuf>, String> {
    publish(outcome, final_path)
}

/// Statistics of a JSONL dataset file, streamed line by line. `token_count` is the caller's
/// tokenizer (the chosen model's); tokens per row and the shares at/above `max_tokens` use it.
pub fn dataset_stats(path: &Path, token_count: &dyn Fn(&str) -> Option<usize>, max_tokens: Option<usize>) -> Result<Value, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(1 << 16, file);
    let mut rows: u64 = 0;
    let mut bad: u64 = 0;
    let mut total_tokens: u64 = 0;
    let mut tokens_known: u64 = 0;
    let mut over: u64 = 0;
    let mut chars_total: u64 = 0;
    let mut roles: HashMap<String, u64> = HashMap::new();
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        rows += 1;
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) else {
            bad += 1;
            continue;
        };
        let text = row_text(&map, "text");
        let joined = if text.is_empty() {
            let mut parts: Vec<String> = Vec::new();
            if let Some(Value::Array(msgs)) = map.get("messages") {
                for m in msgs {
                    if let Some(c) = m["content"].as_str() {
                        parts.push(c.to_owned());
                    }
                    if let Some(r) = m["role"].as_str() {
                        *roles.entry(r.to_owned()).or_insert(0) += 1;
                    }
                }
            }
            if parts.is_empty() {
                for key in ["instruction", "input", "output", "prompt", "chosen", "rejected"] {
                    if let Some(s) = map.get(key).and_then(Value::as_str) {
                        parts.push(s.to_owned());
                    }
                }
            }
            parts.join("\n")
        } else {
            text
        };
        chars_total += joined.chars().count() as u64;
        if let Some(n) = token_count(&joined) {
            tokens_known += 1;
            total_tokens += n as u64;
            if let Some(max) = max_tokens {
                if n > max {
                    over += 1;
                }
            }
        }
    }
    let mut stats = json!({
        "rows": rows,
        "bad_lines": bad,
        "characters": chars_total,
        "roles": roles,
        "tokens_known_rows": tokens_known,
        "total_tokens": total_tokens,
        "mean_tokens": if tokens_known > 0 { total_tokens as f64 / tokens_known as f64 } else { 0.0 },
    });
    if let Some(max) = max_tokens {
        stats["max_tokens"] = json!(max);
        stats["rows_over_max_tokens"] = json!(over);
        stats["share_over_max_tokens"] = json!(if rows > 0 { over as f64 / rows as f64 } else { 0.0 });
    }
    Ok(stats)
}

/// Reads one page of a dataset file (1-based page, `per_page` rows) with an optional substring
/// search over the whole line. Rows past the search are skipped without loading the file.
fn line_index_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().and_then(|n| n.to_str()).unwrap_or("dataset").to_owned();
    name.push_str(".lines.bin");
    path.with_file_name(name)
}

/// Byte offset of every line of a dataset file, cached as a binary sidecar (8 bytes per line,
/// header = file size + mtime nanoseconds) next to the file and rebuilt when it changed.
/// Paging reads by position; search scans the file once, in one pass.
pub fn line_index(path: &Path) -> Result<Vec<u64>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    let size = meta.len();
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let index_path = line_index_path(path);
    if let Ok(bytes) = std::fs::read(&index_path) {
        if bytes.len() >= 16 {
            let head_size = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let head_mtime = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            if head_size == size && head_mtime == mtime && (bytes.len() - 16) % 8 == 0 {
                let mut offsets = Vec::with_capacity((bytes.len() - 16) / 8);
                for chunk in bytes[16..].as_chunks::<8>().0 {
                    offsets.push(u64::from_le_bytes(*chunk));
                }
                return Ok(offsets);
            }
        }
    }
    let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 16, file);
    let mut offsets: Vec<u64> = Vec::new();
    offsets.push(0);
    let mut pos: u64 = 0;
    let mut buf = [0u8; 65536];
    use std::io::Read as _;
    loop {
        let read = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        for (i, &b) in buf[..read].iter().enumerate() {
            if b == b'\n' && (pos + i as u64 + 1) < size {
                offsets.push(pos + i as u64 + 1);
            }
        }
        pos += read as u64;
    }
    let mut bytes: Vec<u8> = Vec::with_capacity(16 + offsets.len() * 8);
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(&mtime.to_le_bytes());
    for off in &offsets {
        bytes.extend_from_slice(&off.to_le_bytes());
    }
    let _ = std::fs::write(&index_path, bytes);
    Ok(offsets)
}

fn read_line_at(path: &Path, offset: u64) -> Result<String, String> {
    use std::io::{BufRead, Seek, SeekFrom};
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    let mut reader = BufReader::with_capacity(1 << 16, file);
    let mut line = String::new();
    reader.read_line(&mut line).map_err(|e| e.to_string())?;
    Ok(line)
}

pub fn dataset_page(path: &Path, page: u64, per_page: u64, query: &str) -> Result<Value, String> {
    let per_page = per_page.clamp(1, 500);
    let page = page.max(1);
    let needle = query.trim().to_lowercase();
    let offsets = line_index(path)?;
    let total_lines = offsets.len() as u64;
    let mut rows: Vec<Value> = Vec::new();
    if needle.is_empty() {
        let start = (page - 1) * per_page;
        for i in start..(start + per_page).min(total_lines) {
            let line = read_line_at(path, offsets[i as usize])?;
            let value: Value = serde_json::from_str(line.trim()).unwrap_or(Value::String(line.trim().to_owned()));
            rows.push(json!({"line": i + 1, "row": value}));
        }
        return Ok(json!({
            "page": page,
            "per_page": per_page,
            "matched": total_lines,
            "pages": total_lines.div_ceil(per_page),
            "rows": rows,
        }));
    }
    // Search: one pass over the file, one open, lines matched as they stream by.
    let mut matched: u64 = 0;
    let start = (page - 1) * per_page;
    {
        use std::io::BufRead;
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let reader = BufReader::with_capacity(1 << 16, file);
        for (i, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            if !line.to_lowercase().contains(&needle) {
                continue;
            }
            if matched >= start && (matched - start) < per_page {
                let value: Value = serde_json::from_str(line.trim()).unwrap_or(Value::String(line.trim().to_owned()));
                rows.push(json!({"line": i as u64 + 1, "row": value}));
            }
            matched += 1;
        }
    }
    let _ = offsets;
    Ok(json!({
        "page": page,
        "per_page": per_page,
        "matched": matched,
        "pages": matched.div_ceil(per_page),
        "rows": rows,
    }))
}

/// Rewrites one row (by 1-based line number) of a dataset file through a temporary file.
pub fn dataset_replace_row(path: &Path, line_no: u64, new_row: &Map<String, Value>) -> Result<(), String> {
    rewrite_lines(path, |n, _line| {
        if n == line_no {
            Some(serde_json::to_string(&Value::Object(new_row.clone())).unwrap_or_default())
        } else {
            None
        }
    })
}

/// Deletes one row (by 1-based line number) of a dataset file through a temporary file.
pub fn dataset_delete_row(path: &Path, line_no: u64) -> Result<(), String> {
    rewrite_lines(path, |n, _line| if n == line_no { Some(String::new()) } else { None })
}

fn rewrite_lines<F: FnMut(u64, &str) -> Option<String>>(path: &Path, mut f: F) -> Result<(), String> {
    let tmp = path.with_extension(format!("jsonl.tmp{}", std::process::id()));
    {
        let input = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let reader = BufReader::with_capacity(1 << 16, input);
        let output = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::with_capacity(1 << 16, output);
        let mut n: u64 = 0;
        for line in reader.lines() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            n += 1;
            match f(n, &line) {
                Some(replacement) => {
                    if !replacement.is_empty() {
                        writer.write_all(replacement.as_bytes()).map_err(|e| e.to_string())?;
                        writer.write_all(b"\n").map_err(|e| e.to_string())?;
                    }
                }
                None => {
                    writer.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
                    writer.write_all(b"\n").map_err(|e| e.to_string())?;
                }
            }
        }
        writer.flush().map_err(|e| e.to_string())?;
    }
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(line_index_path(path));
    Ok(())
}

/// Three ready-made recipes: questions from a document, cleaning a dataset, preference pairs,
/// and extraction of structured fields. Each is a complete versioned recipe the pages can load.
pub fn preset_recipes() -> Vec<Value> {
    vec![
        json!({
            "version": 1, "name": "questions-from-document", "seed": 3407,
            "blocks": [
                {"id": "doc", "kind": "file", "path": "document.md", "format": "document", "chunk_chars": 3000},
                {"id": "qa", "kind": "generate", "from": "doc", "provider": null, "model": null,
                 "prompt": "Write one question and a short answer about this text.\n\n{text}",
                 "into": "assistant", "mode": "text", "concurrency": 4},
                {"id": "keep", "kind": "filter", "from": "qa", "rules": [
                    {"type": "length", "field": "assistant", "min_chars": 20},
                    {"type": "duplicate", "field": "assistant"},
                ]},
                {"id": "out", "kind": "output", "from": "keep", "format": "messages"},
            ]
        }),
        json!({
            "version": 1, "name": "clean-dataset", "seed": 3407,
            "blocks": [
                {"id": "src", "kind": "file", "path": "raw.jsonl", "format": "jsonl"},
                {"id": "keep", "kind": "filter", "from": "src", "rules": [
                    {"type": "length", "field": "text", "min_chars": 10},
                    {"type": "duplicate", "field": "text"},
                    {"type": "duplicate", "field": "text", "near": 0.9},
                ]},
                {"id": "ord", "kind": "shuffle", "from": "keep"},
                {"id": "out", "kind": "output", "from": "ord", "format": "messages"},
            ]
        }),
        json!({
            "version": 1, "name": "preference-pairs", "seed": 3407,
            "blocks": [
                {"id": "src", "kind": "file", "path": "pairs.jsonl", "format": "jsonl"},
                {"id": "keep", "kind": "check", "from": "src", "rules": [
                    {"type": "expr", "expr": "has(\"chosen\") and has(\"rejected\")"},
                ]},
                {"id": "out", "kind": "output", "from": "keep", "format": "preference"},
            ]
        }),
        json!({
            "version": 1, "name": "extract-fields", "seed": 3407,
            "blocks": [
                {"id": "doc", "kind": "file", "path": "document.md", "format": "document", "chunk_chars": 3000},
                {"id": "fields", "kind": "generate", "from": "doc", "mode": "structured", "provider": null, "model": null,
                 "prompt": "Extract the fields as JSON.\n\n{text}"},
                {"id": "out", "kind": "output", "from": "fields", "format": "messages"},
            ]
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn expressions_cover_the_fixed_functions() {
        let r = row(&[("name", json!("Ada")), ("age", json!(36)), ("tags", json!(["math"]))]);
        assert_eq!(evaluate("age >= 18 and len(name) == 3", &r).unwrap(), json!(true));
        assert_eq!(evaluate("contains(lower(name), \"ada\")", &r).unwrap(), json!(true));
        assert_eq!(evaluate("has(\"tags\")", &r).unwrap(), json!(true));
        assert_eq!(evaluate("not (age < 18)", &r).unwrap(), json!(true));
        assert!(evaluate("exec(name)", &r).is_err(), "no code from a recipe");
        assert!(evaluate("age = 3", &r).is_err());
        assert!(evaluate("age >=", &r).is_err());
    }

    #[test]
    fn templates_substitute_and_refuse_missing_fields() {
        let r = row(&[("name", json!("Ada"))]);
        assert_eq!(render("Hello {name}!", &r).unwrap(), "Hello Ada!");
        assert!(render("Hello {missing}", &r).is_err());
        assert_eq!(render("{{name}}", &r).unwrap(), "{name}");
    }

    #[test]
    fn chunking_keeps_every_character_of_small_paragraphs() {
        let text = "One para.\n\nTwo para here.\n\nThree.";
        let pieces = chunk_text(text, 4000);
        assert_eq!(pieces.len(), 1);
        let pieces = chunk_text(&"word ".repeat(300), 100);
        assert!(pieces.iter().all(|p| p.chars().count() <= 100));
        assert!(pieces.iter().map(|p| p.len()).sum::<usize>() > 1000);
    }

    #[test]
    fn check_names_the_block_that_causes_the_error() {
        let recipe = json!({"version": 1, "blocks": [
            {"id": "a", "kind": "file"},
            {"id": "b", "kind": "what", "from": "a"},
            {"id": "o", "kind": "output", "from": "b", "format": "messages"},
        ]});
        let report = check(&recipe);
        assert!(!report.ok);
        let text = report.issues.iter().map(|i| format!("{}: {}", i.block.as_deref().unwrap_or("-"), i.message)).collect::<Vec<_>>().join("\n");
        assert!(text.contains("a:"), "{text}");
        assert!(text.contains("b:"), "{text}");
    }

    #[test]
    fn language_guess_covers_the_interface_languages() {
        assert_eq!(guess_language("The cat is on the table and it is happy for you."), "en");
        assert_eq!(guess_language("Die Katze ist auf dem Tisch und sie ist nicht glücklich."), "de");
        assert_eq!(guess_language("Le chat est sur la table et il est dans la maison."), "fr");
        assert_eq!(guess_language("这是一个关于猫的句子，它在桌子上。"), "zh");
    }

    #[test]
    fn near_duplicate_uses_the_shingle_overlap() {
        let a: HashSet<u64> = shingle_hashes("the quick brown fox jumps over the lazy dog near the river bank").into_iter().collect();
        let b: HashSet<u64> = shingle_hashes("the quick brown fox jumps over the lazy dog near the river bank today").into_iter().collect();
        assert!(jaccard(&a, &b) > 0.8);
        let c: HashSet<u64> = shingle_hashes("completely other words about cooking pasta with tomato sauce").into_iter().collect();
        assert!(jaccard(&a, &c) < 0.2);
    }

    #[test]
    fn rules_reject_with_a_reason() {
        // Restored in full (point 9): length, duplicate and expr verdicts, each against a
        // fresh state where the rule needs one. A rejection is `Rejected(reason)`; a
        // malformed rule or an unverifiable candidate is `Failed` and fails the run.
        let mut never = |_: usize, _: &str, _: &str| -> Result<Option<f64>, String> { Ok(None) };
        let r = row(&[("t", json!("hello world"))]);
        // length: too short rejects with a reason; long enough keeps.
        let mut state = DupState::new();
        assert!(matches!(
            apply_rule(&json!({"type": "length", "field": "t", "min_chars": 20}), 0, &r, &mut state, &mut never),
            RuleOutcome::Rejected(ref why) if why.contains("characters")
        ));
        assert!(matches!(apply_rule(&json!({"type": "length", "field": "t", "min_chars": 5}), 0, &r, &mut state, &mut never), RuleOutcome::Kept));
        // duplicate (exact): first keeps, second rejects; the near form keeps the first too.
        let mut state = DupState::new();
        assert!(matches!(apply_rule(&json!({"type": "duplicate", "field": "t"}), 0, &r, &mut state, &mut never), RuleOutcome::Kept));
        assert!(matches!(
            apply_rule(&json!({"type": "duplicate", "field": "t"}), 0, &r, &mut state, &mut never),
            RuleOutcome::Rejected(ref why) if why.contains("duplicate")
        ));
        let mut state = DupState::new();
        assert!(matches!(apply_rule(&json!({"type": "duplicate", "field": "t", "near": 0.8}), 0, &r, &mut state, &mut never), RuleOutcome::Kept));
        // expr: true keeps, false rejects with the expression named.
        let mut state = DupState::new();
        assert!(matches!(apply_rule(&json!({"type": "expr", "expr": "len(t) > 5"}), 0, &r, &mut state, &mut never), RuleOutcome::Kept));
        assert!(matches!(
            apply_rule(&json!({"type": "expr", "expr": "len(t) > 50"}), 0, &r, &mut state, &mut never),
            RuleOutcome::Rejected(ref why) if why.contains("len(t) > 50")
        ));
        // A malformed rule fails the run; it must never read as a rejection of the row.
        assert!(matches!(
            apply_rule(&json!({"type": "regex"}), 0, &r, &mut state, &mut never),
            RuleOutcome::Failed(ref why) if why.contains("pattern")
        ));
        // An unverifiable near-duplicate candidate fails the run, never "no duplicate".
        let mut state = DupState::new();
        assert!(matches!(apply_rule(&json!({"type": "duplicate", "field": "t", "near": 0.8}), 0, &r, &mut state, &mut never), RuleOutcome::Kept));
        let mut unreadable = |_: usize, _: &str, _: &str| -> Result<Option<f64>, String> { Ok(None) };
        let twin = row(&[("t", json!("hello world"))]);
        assert!(matches!(
            apply_rule(&json!({"type": "duplicate", "field": "t", "near": 0.8}), 0, &twin, &mut state, &mut unreadable),
            RuleOutcome::Failed(_)
        ));
    }

    #[test]
    fn shuffle_is_the_same_for_the_same_seed() {
        assert_eq!(shuffle_positions(50, 7), shuffle_positions(50, 7));
        assert_ne!(shuffle_positions(50, 7), shuffle_positions(50, 8));
        let mut sorted = shuffle_positions(50, 7);
        sorted.sort();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
    }

    #[test]
    fn output_formats_cover_train_and_preference_rows() {
        let r = row(&[("instruction", json!("Hi")), ("output", json!("Hello"))]);
        assert_eq!(format_row(&r, "messages").unwrap()["messages"][0]["content"], "Hi");
        assert_eq!(format_row(&r, "messages").unwrap()["messages"][1]["content"], "Hello");
        assert_eq!(format_row(&r, "alpaca").unwrap()["output"], "Hello");
        let pair = row(&[("prompt", json!("Q?")), ("chosen", json!("good")), ("rejected", json!("bad"))]);
        let pref = format_row(&pair, "preference").unwrap();
        assert_eq!(pref["chosen"], "good");
    }

    #[test]
    fn presets_check_clean() {
        for recipe in preset_recipes() {
            let report = check(&recipe);
            assert!(report.ok, "{}: {:?}", recipe["name"], report.issues.iter().map(|i| &i.message).collect::<Vec<_>>());
        }
    }

    #[test]
    fn csv_quoting_and_embedded_newlines_survive() {
        let text = "a,b\n\"x,y\",\"line1\nline2\"\nplain,2\n";
        let rows = csv_rows(text, b',').unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["a"], "x,y");
        assert_eq!(rows[0]["b"], "line1\nline2");
    }
}






#[cfg(test)]
mod review_pref_tests {
    use super::*;

    fn r(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn preference_rows_are_all_strings_or_all_turns_never_mixed() {
        // Text source: all three strings (the training loader reads them as-is).
        let text_row = r(&[("prompt", json!("Q?")), ("chosen", json!("good")), ("rejected", json!("bad"))]);
        let out = format_row(&text_row, "preference").unwrap();
        assert_eq!(out["prompt"], "Q?");
        assert_eq!(out["chosen"], "good");
        assert_eq!(out["rejected"], "bad");
        // Turns source: all three lists of {role, content}.
        let turn_row = r(&[
            ("prompt", json!([{"role": "user", "content": "Q?"}])),
            ("chosen", json!([{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "good"}])),
            ("rejected", json!("bad")),
        ]);
        let out = format_row(&turn_row, "preference").unwrap();
        assert!(out["prompt"].is_array(), "{out:?}");
        assert!(out["chosen"].is_array(), "{out:?}");
        assert!(out["rejected"].is_array(), "{out:?}");
        assert_eq!(out["rejected"].as_array().unwrap().len(), 1, "{out:?}");
        assert_eq!(out["rejected"][0]["content"], "bad");
    }

    #[test]
    fn a_preference_row_without_a_prompt_goes_to_problems() {
        let row = r(&[("chosen", json!("good")), ("rejected", json!("bad"))]);
        assert!(format_row(&row, "preference").is_err());
    }

    #[test]
    fn feedback_rows_carry_prompt_completion_and_label() {
        let row = r(&[("prompt", json!("Q?")), ("completion", json!("A")), ("label", json!(true))]);
        let out = format_row(&row, "feedback").unwrap();
        assert_eq!(out["prompt"], "Q?");
        assert_eq!(out["completion"], "A");
        assert_eq!(out["label"], true);
        let turns = r(&[
            ("prompt", json!([{"role": "user", "content": "Q?"}])),
            ("completion", json!([{"role": "assistant", "content": "A"}])),
            ("label", json!(false)),
        ]);
        let out = format_row(&turns, "feedback").unwrap();
        assert!(out["prompt"].is_array() && out["completion"].is_array(), "{out:?}");
        assert_eq!(out["label"], false);
    }
}

#[cfg(test)]
mod review_gen_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    /// A stand-in generator that answers with the seed it was given, so the test can prove that
    /// every row keeps the same seed whatever the concurrency or resume state is.
    struct SeedEcho {
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl Generator for SeedEcho {
        fn generate(&self, rows: &[Map<String, Value>], _cancelled: &std::sync::Arc<AtomicBool>) -> Vec<Result<String, String>> {
            let now = self.in_flight.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            self.max_in_flight.fetch_max(now, AtomicOrdering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            let out = rows
                .iter()
                .map(|r| Ok(format!("seed={}", r.get("seed").and_then(Value::as_u64).unwrap_or(0))))
                .collect();
            self.in_flight.fetch_sub(1, AtomicOrdering::SeqCst);
            out
        }
        fn generate_stream(
            &self,
            next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
            _concurrency: usize,
            cancelled: &std::sync::Arc<AtomicBool>,
            on_row: &mut dyn FnMut(u64, Result<String, String>),
        ) {
            while let Some((index, row)) = next_prompt() {
                let reply = self.generate(std::slice::from_ref(&row), cancelled).into_iter().next().unwrap_or_else(|| Err("empty".into()));
                on_row(index, reply);
            }
        }
    }

    struct SeedHost {
        files: std::collections::HashMap<String, Vec<u8>>,
        gen: std::sync::Arc<SeedEcho>,
    }

    impl Host for SeedHost {
        fn read_file(&self, path: &str) -> Result<Vec<u8>, String> {
            self.files.get(path).cloned().ok_or_else(|| format!("no {path}"))
        }
        fn extract_text(&self, _n: &str, b: &[u8]) -> Result<String, String> {
            Ok(String::from_utf8_lossy(b).into_owned())
        }
        fn fetch_text(&self, _u: &str) -> Result<String, String> {
            Ok(String::new())
        }
        fn hub_files(&self, _d: &str, _r: &str) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
        fn hub_file(&self, _d: &str, _r: &str, _f: &str) -> Result<Vec<u8>, String> {
            Err("no hub".into())
        }
        fn generator(&self, _b: &Value) -> Result<std::sync::Arc<dyn Generator>, String> {
            Ok(self.gen.clone())
        }
        fn token_count(&self, _t: &str) -> Option<usize> {
            None
        }
    }

    fn seed_recipe(concurrency: u64) -> Value {
        let rows: Vec<Value> = (0..12).map(|i| json!({"instruction": format!("q{i}"), "output": "x"})).collect();
        json!({"version": 1, "seed": 99, "blocks": [
            {"id": "s", "kind": "inline", "rows": rows},
            {"id": "g", "kind": "generate", "from": "s", "prompt": "{instruction}", "into": "assistant", "temperature": 0.8, "concurrency": concurrency, "provider": null},
            {"id": "o", "kind": "output", "from": "g", "format": "messages"},
        ]})
    }

    #[test]
    fn seeds_are_the_same_at_any_concurrency_and_after_resume() {
        let gen = std::sync::Arc::new(SeedEcho { in_flight: AtomicUsize::new(0), max_in_flight: AtomicUsize::new(0) });
        let host = SeedHost { files: Default::default(), gen: gen.clone() };
        let dir = std::env::temp_dir().join(format!("fllm-seed-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut outputs: Vec<Vec<u8>> = Vec::new();
        for (run, concurrency) in [(0u64, 1u64), (1, 4), (2, 16)] {
            let work = dir.join(format!("c{concurrency}"));
            let mut opts = RunOptions::new();
            let outcome = super::run(&seed_recipe(concurrency), &host, &work, &mut opts).unwrap();
            assert_eq!(outcome.problems, 0);
            let final_path = dir.join(format!("out{run}.jsonl"));
            publish(&outcome, &final_path).unwrap();
            outputs.push(std::fs::read(&final_path).unwrap());
        }
        assert_eq!(outputs[0], outputs[1], "concurrency 1 vs 4");
        assert_eq!(outputs[0], outputs[2], "concurrency 1 vs 16");
        // Resume: cancel after the cache exists, rerun with resume_dir; output stays identical.
        let work = dir.join("resume");
        let recipe = seed_recipe(4);
        let mut opts = RunOptions { limit: Some(5), ..RunOptions::new() };
        let first = super::run(&recipe, &host, &work, &mut opts).unwrap();
        assert!(first.rows <= 5);
        let mut opts2 = RunOptions { resume_dir: Some(work.clone()), ..RunOptions::new() };
        let resumed = super::run(&recipe, &host, &work, &mut opts2).unwrap();
        let final_path = dir.join("resumed.jsonl");
        publish(&resumed, &final_path).unwrap();
        assert_eq!(std::fs::read(&final_path).unwrap(), outputs[0], "resume keeps every row's seed");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod review2_tests {
    use super::*;

    fn r(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    #[test]
    fn explicit_prompt_means_answer_only_chosen_and_completion() {
        // Point 8: with an explicit prompt, chosen/rejected/completion hold only the answer.
        let pref = r(&[
            ("prompt", json!([{"role": "user", "content": "Q"}])),
            ("chosen", json!([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}])),
            ("rejected", json!([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "B"}])),
        ]);
        let out = format_row(&pref, "preference").unwrap();
        assert_eq!(out["chosen"].as_array().unwrap().len(), 1, "{out:?}");
        assert_eq!(out["chosen"][0]["content"], "A");
        assert_eq!(out["rejected"][0]["content"], "B");
        // Shared-prefix source (ultrafeedback shape: no prompt field, prefix inside both sides).
        let shared = r(&[
            ("chosen", json!([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}])),
            ("rejected", json!([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "B"}])),
        ]);
        let out = format_row(&shared, "preference").unwrap();
        assert_eq!(out["prompt"][0]["content"], "Q");
        assert_eq!(out["chosen"].as_array().unwrap().len(), 1, "{out:?}");
        // Feedback completion with list prompt: completion is the answer only.
        let fb = r(&[
            ("prompt", json!([{"role": "user", "content": "Q"}])),
            ("completion", json!("A")),
            ("label", json!(true)),
        ]);
        let out = format_row(&fb, "feedback").unwrap();
        assert!(out["completion"].is_array());
        assert_eq!(out["completion"].as_array().unwrap().len(), 1, "{out:?}");
        assert_eq!(out["completion"][0]["content"], "A");
    }

    #[test]
    fn where_filter_and_text_format_check_and_run() {
        let recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "inline", "rows": [{"n": 3}, {"n": 9}]},
            {"id": "f", "kind": "filter", "from": "s", "where": "n > 6"},
            {"id": "o", "kind": "output", "from": "f", "format": "text"},
        ]});
        assert!(check(&recipe).ok, "{:?}", check(&recipe).issues.iter().map(|i| &i.message).collect::<Vec<_>>());
        let file_recipe = json!({"version": 1, "blocks": [
            {"id": "s", "kind": "file", "path": "a.txt", "format": "text"},
            {"id": "o", "kind": "output", "from": "s", "format": "text"},
        ]});
        assert!(check(&file_recipe).ok, "{:?}", check(&file_recipe).issues.iter().map(|i| &i.message).collect::<Vec<_>>());
    }

    #[test]
    fn near_index_stays_small_and_finds_near_duplicates() {
        let mut index = NearIndex::new();
        let a = minhash_signature(&shingle_hashes("the quick brown fox jumps over the lazy dog near the river bank today now"));
        index.insert(a.clone());
        let b = minhash_signature(&shingle_hashes("the quick brown fox jumps over the lazy dog near the river bank today now"));
        assert!(!index.candidates(&b, 0.5).is_empty());
        let c = minhash_signature(&shingle_hashes("completely other words about cooking pasta with tomato sauce and basil"));
        assert!(index.candidates(&c, 0.5).is_empty());
        // Flat-table size: 128 u16 per row = 256 bytes, not kilobytes.
        assert_eq!(index.signature_bytes(), 256);
        assert_eq!(index.len(), 1);
    }
}

#[cfg(test)]
mod review3_tests {
    use super::*;
    use std::sync::Mutex as StdMutex;
    use std::time::{Duration, Instant};

    /// Row 0 answers only when the 39 other rows are finished. With refill they pass it in
    /// the seven free places; a run that waits for row 0 before it asks for more prompts
    /// stands still until the limit, and then row 0 is not the last one. No measured time
    /// decides, so a busy machine gives the same result.
    struct SlowFirst {
        finished_order: std::sync::Arc<StdMutex<Vec<u64>>>,
    }

    impl Generator for SlowFirst {
        fn generate_stream(
            &self,
            next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
            concurrency: usize,
            _cancelled: &std::sync::Arc<AtomicBool>,
            on_row: &mut dyn FnMut(u64, Result<String, String>),
        ) {
            let (tx, rx) = std::sync::mpsc::channel::<(u64, Result<String, String>)>();
            let mut handles = Vec::new();
            let mut outstanding = 0usize;
            let mut exhausted = false;
            loop {
                while !exhausted && outstanding < concurrency {
                    let Some((index, row)) = next_prompt() else {
                        exhausted = true;
                        break;
                    };
                    let tx2 = tx.clone();
                    let prompt = row.get("prompt").and_then(Value::as_str).unwrap_or_default().to_owned();
                    let finished = self.finished_order.clone();
                    handles.push(std::thread::spawn(move || {
                        if prompt.contains("row0") {
                            let limit = Instant::now() + Duration::from_secs(60);
                            while finished.lock().unwrap().len() < 39 && Instant::now() < limit {
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        } else {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        let _ = tx2.send((index, Ok(format!("a-{index}"))));
                    }));
                    outstanding += 1;
                }
                if outstanding == 0 {
                    break;
                }
                match rx.recv() {
                    Ok((index, reply)) => {
                        outstanding -= 1;
                        self.finished_order.lock().unwrap().push(index);
                        on_row(index, reply);
                    }
                    Err(_) => break,
                }
            }
            for h in handles {
                let _ = h.join();
            }
        }
    }

    struct SlowHost {
        gen: std::sync::Arc<SlowFirst>,
    }

    impl Host for SlowHost {
        fn read_file(&self, _p: &str) -> Result<Vec<u8>, String> { Err("none".into()) }
        fn extract_text(&self, _n: &str, b: &[u8]) -> Result<String, String> { Ok(String::from_utf8_lossy(b).into_owned()) }
        fn fetch_text(&self, _u: &str) -> Result<String, String> { Ok(String::new()) }
        fn hub_files(&self, _d: &str, _r: &str) -> Result<Vec<String>, String> { Ok(Vec::new()) }
        fn hub_file(&self, _d: &str, _r: &str, _f: &str) -> Result<Vec<u8>, String> { Err("no hub".into()) }
        fn generator(&self, _b: &Value) -> Result<std::sync::Arc<dyn Generator>, String> { Ok(self.gen.clone()) }
        fn token_count(&self, _t: &str) -> Option<usize> { None }
    }

    #[test]
    fn refill_finishes_fast_rows_before_the_slow_first_row() {
        let gen = std::sync::Arc::new(SlowFirst { finished_order: std::sync::Arc::new(StdMutex::new(Vec::new())) });
        let host = SlowHost { gen: gen.clone() };
        let rows: Vec<Value> = (0..40).map(|i| json!({"text": if i == 0 { "row0 slow" } else { "fast" }})).collect();
        let recipe = json!({"version": 1, "seed": 1, "blocks": [
            {"id": "s", "kind": "inline", "rows": rows},
            {"id": "g", "kind": "generate", "from": "s", "prompt": "{text}", "into": "answer", "concurrency": 8, "provider": null},
            {"id": "o", "kind": "output", "from": "g", "format": "text"},
        ]});
        let dir = std::env::temp_dir().join(format!("fllm-refill-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut opts = RunOptions::new();
        let outcome = super::run(&recipe, &host, &dir, &mut opts).unwrap();
        assert_eq!(outcome.problems, 0, "{}", std::fs::read_to_string(&outcome.problems_path).unwrap());
        let order = gen.finished_order.lock().unwrap().clone();
        assert_eq!(order.len(), 40, "{order:?}");
        let pos0 = order.iter().position(|&i| i == 0).unwrap();
        assert_eq!(pos0, 39, "row 0 must finish after all 39 fast rows: {order:?}");
        assert!(order[0] != 0, "{order:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}


#[cfg(test)]
mod review4_measure_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn page_and_search_timings_on_a_large_index() {
        // 200k rows stands in for the 10M file (index is 8 bytes/row; page reads seek).
        // Page 100000 of 10M == page 2000 of 200k at 25/page is past the end; page 8000 is the
        // last page. Search scans once.
        let dir = std::env::temp_dir().join(format!("fllm-page-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big.jsonl");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            use std::io::Write as _;
            for i in 0..200_000u64 {
                writeln!(f, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"question {i}\"}},{{\"role\":\"assistant\",\"content\":\"answer {i}\"}}]}}").unwrap();
            }
        }
        let t0 = Instant::now();
        let page = dataset_page(&path, 8000, 25, "").unwrap();
        eprintln!("page 8000 (last) of 200k: {:?} rows={}", t0.elapsed(), page["rows"].as_array().unwrap().len());
        assert_eq!(page["rows"].as_array().unwrap().len(), 25);
        let t1 = Instant::now();
        let found = dataset_page(&path, 1, 25, "answer 199999").unwrap();
        eprintln!("search to last row of 200k: {:?} matched={}", t1.elapsed(), found["matched"]);
        assert!(found["matched"].as_u64().unwrap_or(0) >= 1);
        let idx_bytes = std::fs::metadata(line_index_path(&path)).map(|m| m.len()).unwrap_or(0);
        eprintln!("binary index bytes for 200k rows: {idx_bytes} ({} bytes/row)", idx_bytes / 200_000);
        assert_eq!(idx_bytes / 200_000, 8);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod review5_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Mutex as StdMutex;
    use std::time::{Duration, Instant};

    /// A generator that answers every prompt after a fixed delay, except row 0 (prompt
    /// containing "slow0") which takes the long delay. It honours the retry contract:
    /// None from next_prompt only stops filling; it asks again after the next finish. It
    /// records how many prompts were handed out while row 0 was still running, which is
    /// what the bounded-reorder test counts.
    struct SlowZero {
        asked: std::sync::Arc<AtomicUsize>,
        finished: std::sync::Arc<StdMutex<Vec<u64>>>,
        slow_ms: u64,
        fast_ms: u64,
    }

    impl Generator for SlowZero {
        fn generate_stream(
            &self,
            next_prompt: &mut dyn FnMut() -> Option<(u64, Map<String, Value>)>,
            concurrency: usize,
            cancelled: &std::sync::Arc<AtomicBool>,
            on_row: &mut dyn FnMut(u64, Result<String, String>),
        ) {
            let (tx, rx) = std::sync::mpsc::channel::<(u64, Result<String, String>)>();
            let mut handles = Vec::new();
            let mut outstanding = 0usize;
            loop {
                while outstanding < concurrency && !cancelled.load(AtomicOrdering::Relaxed) {
                    let Some((index, row)) = next_prompt() else { break };
                    self.asked.fetch_add(1, AtomicOrdering::SeqCst);
                    let slow = row.get("prompt").and_then(Value::as_str).is_some_and(|p| p.contains("slow0"));
                    let delay = Duration::from_millis(if slow { self.slow_ms } else { self.fast_ms });
                    let tx2 = tx.clone();
                    handles.push(std::thread::spawn(move || {
                        std::thread::sleep(delay);
                        let _ = tx2.send((index, Ok(format!("a-{index}"))));
                    }));
                    outstanding += 1;
                }
                if outstanding == 0 {
                    break;
                }
                match rx.recv() {
                    Ok((index, reply)) => {
                        outstanding -= 1;
                        self.finished.lock().unwrap().push(index);
                        on_row(index, reply);
                        if cancelled.load(AtomicOrdering::Relaxed) {
                            drop(tx);
                            for h in handles {
                                let _ = h.join();
                            }
                            while let Some((index, _)) = next_prompt() {
                                on_row(index, Err("cancelled".to_owned()));
                            }
                            return;
                        }
                    }
                    Err(_) => break,
                }
            }
            for h in handles {
                let _ = h.join();
            }
        }
    }

    struct SlowZeroHost {
        gen: std::sync::Arc<SlowZero>,
    }

    impl Host for SlowZeroHost {
        fn read_file(&self, _p: &str) -> Result<Vec<u8>, String> { Err("none".into()) }
        fn extract_text(&self, _n: &str, b: &[u8]) -> Result<String, String> { Ok(String::from_utf8_lossy(b).into_owned()) }
        fn fetch_text(&self, _u: &str) -> Result<String, String> { Ok(String::new()) }
        fn hub_files(&self, _d: &str, _r: &str) -> Result<Vec<String>, String> { Ok(Vec::new()) }
        fn hub_file(&self, _d: &str, _r: &str, _f: &str) -> Result<Vec<u8>, String> { Err("no hub".into()) }
        fn generator(&self, _b: &Value) -> Result<std::sync::Arc<dyn Generator>, String> { Ok(self.gen.clone()) }
        fn token_count(&self, _t: &str) -> Option<usize> { None }
    }

    fn slow_recipe(n: usize, concurrency: u64) -> Value {
        let rows: Vec<Value> = (0..n).map(|i| json!({"text": if i == 0 { "slow0 row".to_owned() } else { format!("fast row {i}") }})).collect();
        json!({"version": 1, "seed": 1, "blocks": [
            {"id": "s", "kind": "inline", "rows": rows},
            {"id": "g", "kind": "generate", "from": "s", "prompt": "{text}", "into": "answer", "concurrency": concurrency, "provider": null},
            {"id": "o", "kind": "output", "from": "g", "format": "text"},
        ]})
    }

    #[test]
    fn reorder_buffer_stops_pulling_past_its_window() {
        // Point 10: with row 0 slow and concurrency 2, the window is 64*2 = 128 finished
        // rows. The generator must be asked for at most window + concurrency prompts
        // before row 0 finishes; without the bound it would be handed all 600 rows and
        // every fast answer would sit in memory behind row 0.
        let gen = std::sync::Arc::new(SlowZero {
            asked: std::sync::Arc::new(AtomicUsize::new(0)),
            finished: std::sync::Arc::new(StdMutex::new(Vec::new())),
            slow_ms: 3000,
            fast_ms: 1,
        });
        let host = SlowZeroHost { gen: gen.clone() };
        let dir = std::env::temp_dir().join(format!("fllm-reorder-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let started = Instant::now();
        let mut opts = RunOptions::new();
        let outcome = super::run(&slow_recipe(600, 2), &host, &dir, &mut opts).unwrap();
        let elapsed = started.elapsed();
        let order = gen.finished.lock().unwrap().clone();
        assert_eq!(outcome.rows, 600, "{}", std::fs::read_to_string(&outcome.problems_path).unwrap());
        assert_eq!(order.len(), 600);
        let pos0 = order.iter().position(|&i| i == 0).unwrap();
        // Row 0 (3 s) finishes after the fast rows that were handed out in the first
        // window (128 buffered + 2 in flight), and BEFORE the rest: without the bound all
        // 599 fast rows would finish first (position 599). Asking resumes after each
        // finish, so the run still completes.
        assert!((120..200).contains(&pos0), "row 0 must finish after the first window but before the unbounded position 599, at position {pos0}");
        assert!(elapsed >= Duration::from_millis(2900), "the slow row really took its time: {elapsed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// (done, total, kept, problems) of one progress report.
    type ProgressRow = (u64, Option<u64>, u64, u64);

    #[test]
    fn progress_reports_by_time_during_a_generate_block() {
        // Point 7: with a slow first row and many fast ones at concurrency 8 (window 512),
        // progress must arrive at least 3 times before the run ends, done must never fall,
        // and the reports carry block, done, total, kept and problems. Rows are 20 ms
        // apart, so a 3 s run yields reports by time, not by row count.
        let gen = std::sync::Arc::new(SlowZero {
            asked: std::sync::Arc::new(AtomicUsize::new(0)),
            finished: std::sync::Arc::new(StdMutex::new(Vec::new())),
            slow_ms: 3000,
            fast_ms: 20,
        });
        let host = SlowZeroHost { gen: gen.clone() };
        let dir = std::env::temp_dir().join(format!("fllm-progress-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let reports: std::sync::Arc<StdMutex<Vec<ProgressRow>>> = std::sync::Arc::new(StdMutex::new(Vec::new()));
        let reports2 = reports.clone();
        let mut opts = RunOptions {
            on_progress: Box::new(move |p: &Progress| {
                if p.kind == "generate" {
                    reports2.lock().unwrap().push((p.done, p.total, p.kept, p.problems));
                }
            }),
            ..RunOptions::new()
        };
        let started = Instant::now();
        let outcome = super::run(&slow_recipe(160, 8), &host, &dir, &mut opts).unwrap();
        let elapsed = started.elapsed();
        assert_eq!(outcome.rows, 160, "{}", std::fs::read_to_string(&outcome.problems_path).unwrap());
        assert!(elapsed >= Duration::from_millis(2900), "run took {elapsed:?}");
        let got = reports.lock().unwrap().clone();
        assert!(got.len() >= 3, "at least 3 progress reports before the end, got {}: {got:?}", got.len());
        for w in got.windows(2) {
            assert!(w[1].0 >= w[0].0, "done must never fall: {} -> {}", w[0].0, w[1].0);
        }
        assert_eq!(got.last().map(|r| r.0), Some(160), "final report carries done = 160: {got:?}");
        assert!(got.iter().all(|r| r.1 == Some(160)), "total is the input size throughout: {got:?}");
        assert_eq!(got.last().map(|r| r.2), Some(160), "kept reaches 160 at the end");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod ten_million_measure {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "measurement only: page 100000 and a search on a real 10M-row file; run with --ignored; the file is generated under the temp dir and removed afterwards"]
    fn page_100000_and_search_on_ten_million_rows() {
        let dir = std::env::temp_dir().join(format!("fllm-10m-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big10m.jsonl");
        let t_gen = Instant::now();
        {
            let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&path).unwrap());
            for i in 0..10_000_000u64 {
                writeln!(f, "{{\"messages\":[{{\"role\":\"user\",\"content\":\"question {i}\"}},{{\"role\":\"assistant\",\"content\":\"answer {i}\"}}]}}").unwrap();
            }
            f.flush().unwrap();
        }
        eprintln!("M10M generated 10000000 rows in {:?} size={}MB", t_gen.elapsed(), std::fs::metadata(&path).unwrap().len() / 1_000_000);
        // Page 100000 at 100 per page is the last page (10M / 100 = 100000 pages).
        let t0 = Instant::now();
        let page = dataset_page(&path, 100000, 100, "").unwrap();
        eprintln!("M10M page 100000 (100 rows, cold index build included): {:?} rows={} matched={}", t0.elapsed(), page["rows"].as_array().unwrap().len(), page["matched"]);
        assert_eq!(page["rows"].as_array().unwrap().len(), 100);
        assert_eq!(page["matched"], 10_000_000);
        let t0 = Instant::now();
        let page2 = dataset_page(&path, 100000, 100, "").unwrap();
        eprintln!("M10M page 100000 (warm index): {:?} rows={}", t0.elapsed(), page2["rows"].as_array().unwrap().len());
        assert_eq!(page2["rows"].as_array().unwrap().len(), 100);
        // Search for a term that appears once, at the end of the file.
        let t0 = Instant::now();
        let found = dataset_page(&path, 1, 25, "answer 9999999").unwrap();
        eprintln!("M10M search 'answer 9999999' (last row): {:?} matched={}", t0.elapsed(), found["matched"]);
        assert!(found["matched"].as_u64().unwrap_or(0) >= 1);
        let idx_bytes = std::fs::metadata(line_index_path(&path)).map(|m| m.len()).unwrap_or(0);
        eprintln!("M10M binary index bytes: {idx_bytes} ({} bytes/row)", idx_bytes / 10_000_000);
        assert_eq!(idx_bytes / 10_000_000, 8);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
