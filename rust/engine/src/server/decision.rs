//! Decision models ("System One"): `POST /v1/systemone` answers typed questions about a `state` with probabilities
//! instead of text. The request and the answer have the shape of the TypeSafe API, as in llama.cpp.
//!
//! Every question becomes one ordinary request to the scheduler that reads the logits of its label tokens at the end of
//! the prompt. So the questions of a request are batched, and the state they share is read once (prefix cache).
//!
//! The kind of model comes from the GGUF: `<arch>.decision.type`, the `systemone` template, the temperatures and the
//! labels. The supported kinds are those that answer with one token of a causal decoder (see [`Kind`]).
use super::*;
use fllm_gguf_probe::MappedGguf;
use serde_json::Map;
use std::collections::BTreeMap;

/// A `state` that is shared by several questions is computed by the first of them alone when it has at least this many
/// tokens; below that, waiting for the first question costs more than reading the state again.
const SHARED_STATE_TOKENS: usize = 256;
const MAX_QUESTIONS: usize = 512;
/// h2o-lightning: a longer state keeps its head and its tail.
const H2O_MAX_STATE_TOKENS: usize = 32_000;
/// lev reads a yes/no question from a rating scale: 0 = certainly no, 8 = certainly yes.
const LEV_RATINGS: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    OpenJev,
    Lev,
    Nimble,
    PplxDecider,
    Lfm2D1,
    H2oLightning,
}

impl Kind {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "openjev" => Self::OpenJev,
            "lev" => Self::Lev,
            "nimble" => Self::Nimble,
            "pplx-decider" => Self::PplxDecider,
            "lfm2-d1" => Self::Lfm2D1,
            "h2o-lightning" => Self::H2oLightning,
            _ => return None,
        })
    }

    /// "yes" is the first option of a yes/no question.
    fn true_first(self) -> bool {
        matches!(self, Self::OpenJev | Self::Lfm2D1 | Self::H2oLightning)
    }
}

/// What the GGUF says about its decision head.
#[derive(Clone, Debug)]
pub struct DecisionSpec {
    /// `<arch>.decision.type` as written in the file.
    pub type_name: String,
    template: String,
    temperatures: BTreeMap<String, f64>,
    /// Added to the logit of a level: number of levels -> one offset per level.
    score_bias: BTreeMap<usize, Vec<f64>>,
    labels: Vec<String>,
}

impl DecisionSpec {
    pub(super) fn from_gguf(mapping: &MappedGguf) -> Option<Self> {
        Self::from_lookup(mapping.index().metadata.iter().map(|(k, v)| (k.as_str(), v)))
    }

    #[cfg(test)]
    pub(super) fn from_json(metadata: &Value) -> Option<Self> {
        Self::from_lookup(metadata.as_object()?.iter().map(|(k, v)| (k.as_str(), v)))
    }

    fn from_lookup<'a>(entries: impl Iterator<Item = (&'a str, &'a Value)>) -> Option<Self> {
        let mut spec =
            Self { type_name: String::new(), template: String::new(), temperatures: BTreeMap::new(), score_bias: BTreeMap::new(), labels: Vec::new() };
        for (key, value) in entries {
            if key == "tokenizer.chat_template.systemone" {
                spec.template = crate::chat_template::normalize(value.as_str().unwrap_or_default());
                continue;
            }
            let Some((_, name)) = key.split_once(".decision.") else { continue };
            if name == "type" {
                spec.type_name = value.as_str().unwrap_or_default().to_owned();
            } else if name == "labels" {
                spec.labels = value.as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            } else if let Some(bucket) = name.strip_prefix("temperature.") {
                if let Some(t) = value.as_f64().filter(|t| *t > 0.0) {
                    spec.temperatures.insert(bucket.to_owned(), t);
                }
            } else if let Some((levels, level)) = name.strip_prefix("score_bias.").and_then(|r| r.split_once('.')) {
                if let (Ok(levels), Ok(level), Some(bias)) = (levels.parse::<usize>(), level.parse::<usize>(), value.as_f64()) {
                    if (2..=255).contains(&levels) && level < levels {
                        spec.score_bias.entry(levels).or_insert_with(|| vec![0.0; levels])[level] = bias;
                    }
                }
            }
        }
        (!spec.type_name.is_empty()).then_some(spec)
    }
}

/// The decision head of the loaded model, ready to answer.
pub(super) struct DecisionModel {
    spec: DecisionSpec,
    kind: Kind,
    /// One token per option and its text (empty for lfm2-d1, whose labels depend on the question).
    labels: Vec<(u32, String)>,
    max_options: usize,
    /// h2o-lightning: the special tokens that are quoted in the input, longest first.
    quoted: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuestionType {
    Choice,
    Score,
    Noul,
}

impl QuestionType {
    fn name(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
}

#[derive(Clone, Debug)]
struct Question {
    id: String,
    kind: QuestionType,
    instructions: Value,
    /// Key and description (null when the request gives none).
    options: Vec<(String, Value)>,
}

/// One prompt and the tokens its answer is read from. The score of an output is the largest logit of its group.
struct Read {
    prompt: Vec<i64>,
    groups: Vec<Vec<u32>>,
}

fn single_token(tokenizer: &TokenizerBundle, text: &str) -> Option<u32> {
    match tokenizer.encode_plain(text).ok()?.as_slice() {
        [id] => Some(*id),
        _ => None,
    }
}

/// `json.dumps` of Python, through the filter the chat templates use.
fn py_json(value: &Value, arguments: &str) -> Result<String, String> {
    crate::chat_template::render(&format!("{{{{ v|tojson({arguments}) }}}}"), &json!({ "v": value }))
}

/// A special token written in the text of a request must stay text: `<|name|>` becomes `<¦name¦>`.
fn escape_special(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("<|") {
        out.push_str(&rest[..at]);
        let tail = &rest[at + 2..];
        let len = tail.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
        if len > 0 && tail[len..].starts_with("|>") {
            out.push_str("<\u{a6}");
            out.push_str(&tail[..len]);
            out.push_str("\u{a6}>");
            rest = &tail[len + 2..];
        } else {
            out.push_str("<|");
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

fn map_strings(value: &Value, f: &dyn Fn(&str) -> String) -> Value {
    match value {
        Value::String(s) => Value::String(f(s)),
        Value::Array(items) => Value::Array(items.iter().map(|v| map_strings(v, f)).collect()),
        Value::Object(map) => Value::Object(map.iter().map(|(k, v)| (f(k), map_strings(v, f))).collect()),
        other => other.clone(),
    }
}

fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        Value::Object(map) => {
            let sorted: BTreeMap<&String, &Value> = map.iter().collect();
            Value::Object(sorted.into_iter().map(|(k, v)| (k.clone(), sort_keys(v))).collect())
        }
        other => other.clone(),
    }
}

fn parse_question(kind: Kind, max_options: usize, id: &str, q: &Value) -> Result<Question, String> {
    let fail = |message: &str| Err(format!("questions.{id}: {message}"));
    let h2o = kind == Kind::H2oLightning;
    let Some(fields) = q.as_object() else { return fail("must be an object") };
    let instructions = match fields.get("instructions") {
        Some(v) if !v.is_null() || h2o => v.clone(),
        None if h2o => json!(""),
        _ => return fail("\"instructions\" must be provided"),
    };
    let criteria = fields.get("criteria").cloned().unwrap_or(Value::Null);
    for unsupported in ["multiple", "range", "step", "max"] {
        if fields.get(unsupported).is_some_and(|v| !v.is_null() && *v != json!(false)) {
            return fail(&format!("\"{unsupported}\" is not supported by this model"));
        }
    }
    let (question_type, options) = match fields.get("type").and_then(Value::as_str).unwrap_or(if h2o { "choice" } else { "" }) {
        "choice" => {
            let Some(map) = criteria.as_object().filter(|m| !m.is_empty()) else {
                return fail("\"criteria\" must be a non-empty object");
            };
            (QuestionType::Choice, map.iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>())
        }
        "score" => {
            let levels = if h2o { 1..=max_options } else { 2..=10 };
            let Some(list) = criteria.as_array().filter(|l| levels.contains(&l.len())) else {
                return fail(&format!("\"criteria\" must be an array of {} to {} levels", levels.start(), levels.end()));
            };
            (QuestionType::Score, list.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect())
        }
        "noul" => {
            if !criteria.is_null() && !criteria.is_object() {
                return fail("\"criteria\" must be an object");
            }
            let describe = |key: &str, alias: &str| {
                let found = criteria.get(key).or_else(|| if h2o { criteria.get(alias) } else { None });
                (key.to_owned(), found.cloned().unwrap_or(Value::Null))
            };
            let mut options = vec![describe("false", "no"), describe("true", "yes")];
            if kind.true_first() {
                options.reverse();
            }
            (QuestionType::Noul, options)
        }
        _ => return fail("\"type\" must be one of: choice, score, noul"),
    };
    if options.len() > max_options {
        return fail(&format!("too many options ({}), this model supports at most {max_options}", options.len()));
    }
    Ok(Question { id: id.to_owned(), kind: question_type, instructions, options })
}

impl DecisionModel {
    pub(super) fn new(spec: &DecisionSpec, tokenizer: &TokenizerBundle) -> Result<Self, String> {
        let kind = Kind::parse(&spec.type_name).ok_or_else(|| format!("decision models of type {:?} are not supported yet", spec.type_name))?;
        if spec.template.is_empty() {
            return Err("the decision model has no \"systemone\" template".into());
        }
        let mut labels: Vec<(u32, String)> = Vec::new();
        match kind {
            Kind::OpenJev => {
                for c in ('A'..='Z').chain('a'..='z') {
                    let text = c.to_string();
                    let id = single_token(tokenizer, &text).ok_or_else(|| format!("decision label {text:?} is not a single token"))?;
                    labels.push((id, text));
                }
            }
            Kind::Lev | Kind::Nimble | Kind::PplxDecider => {
                let pairs = ('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
                for text in ('A'..='Z').map(String::from).chain(pairs) {
                    if labels.len() == 255 {
                        break;
                    }
                    if let Some(id) = single_token(tokenizer, &text) {
                        labels.push((id, text));
                    }
                }
            }
            Kind::H2oLightning => {
                for text in &spec.labels {
                    match single_token(tokenizer, text) {
                        Some(id) if labels.iter().all(|(other, _)| *other != id) => labels.push((id, text.clone())),
                        _ => return Err(format!("decision label {text:?} is not a single distinct token")),
                    }
                }
            }
            Kind::Lfm2D1 => {}
        }
        let max_options = if kind == Kind::Lfm2D1 { 255 } else { labels.len() };
        if max_options < LEV_RATINGS {
            return Err("the decision model has too few labels".into());
        }
        let mut quoted = if kind == Kind::H2oLightning { tokenizer.special_texts() } else { Vec::new() };
        quoted.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Ok(Self { spec: spec.clone(), kind, labels, max_options, quoted })
    }

    pub(super) fn type_name(&self) -> &str {
        &self.spec.type_name
    }

    fn questions(&self, body: &Value) -> Result<Vec<Question>, String> {
        match body.get("state") {
            Some(state) if !state.is_null() || self.kind == Kind::Lfm2D1 => {}
            _ => return Err("\"state\" must be provided".into()),
        }
        for key in ["files", "images", "audio", "videos"] {
            if body.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
                return Err(format!("\"{key}\" is not supported yet: this server answers questions about text"));
            }
        }
        for key in ["score_readout", "abstain_below", "set_size"] {
            if body.get(key).is_some_and(|v| !v.is_null()) {
                return Err(format!("\"{key}\" is not supported by this model"));
            }
        }
        let Some(map) = body.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty()) else {
            return Err("\"questions\" must be a non-empty object".into());
        };
        if map.len() > MAX_QUESTIONS {
            return Err(format!("at most {MAX_QUESTIONS} questions per request"));
        }
        map.iter().map(|(id, q)| parse_question(self.kind, self.max_options, id, q)).collect()
    }

    /// h2o-lightning: special tokens written in the input are quoted with JSON escapes.
    fn h2o_quote(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            match self.quoted.iter().find(|s| rest.starts_with(s.as_str())) {
                Some(hit) => {
                    out.push_str(&hit.replace('<', "\\u003c").replace('>', "\\u003e"));
                    rest = &rest[hit.len()..];
                }
                None => {
                    out.push(c);
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        out
    }

    /// Done once per request.
    fn prepare_state(&self, state: &Value, tokenizer: &TokenizerBundle) -> Result<Value, String> {
        if self.kind != Kind::H2oLightning {
            return Ok(map_strings(state, &escape_special));
        }
        let mut text = match state {
            Value::String(s) => s.clone(),
            other => py_json(other, "separators=(',', ':')")?,
        };
        if text.len() > H2O_MAX_STATE_TOKENS {
            let ids = tokenizer.encode_without_bos(&text)?;
            if ids.len() > H2O_MAX_STATE_TOKENS {
                let half = H2O_MAX_STATE_TOKENS / 2;
                text = format!("{}\n...\n{}", tokenizer.decode(&ids[..half], false)?, tokenizer.decode(&ids[ids.len() - half..], false)?);
            }
        }
        Ok(Value::String(self.h2o_quote(&text)))
    }

    /// The labels of an lfm2-d1 question: their texts, and for each the tokens that count as this answer.
    fn d1_labels(question: &Question, tokenizer: &TokenizerBundle) -> Result<Vec<(String, Vec<u32>)>, String> {
        let singles = |forms: &[String]| {
            let mut out: Vec<u32> = Vec::new();
            for id in forms.iter().filter_map(|f| single_token(tokenizer, f)) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            out
        };
        if question.kind != QuestionType::Choice {
            return question
                .options
                .iter()
                .map(|(key, _)| {
                    let forms: &[&str] = match (question.kind, key.as_str()) {
                        (QuestionType::Score, key) => &[key],
                        (_, "true") => &["yes", "Yes", "YES"],
                        _ => &["no", "No", "NO"],
                    };
                    let group = singles(&forms.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
                    if group.is_empty() {
                        return Err(format!("decision label is not a single token: {key}"));
                    }
                    Ok((key.clone(), group))
                })
                .collect();
        }
        let letters = question.options.iter().all(|(k, _)| k.len() == 1 && k.as_bytes()[0].is_ascii_alphabetic());
        let count = question.options.len();
        let pool: Vec<String> = ('A'..='Z')
            .map(String::from)
            .chain((0..100).map(|i| format!("{i:02}")))
            .chain(('a'..='z').map(String::from))
            .chain((0..200).map(|i| format!("#{i}")))
            .chain(('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}"))))
            .collect();
        let mut used: Vec<u32> = Vec::new();
        let mut out = Vec::with_capacity(count);
        for (i, (key, _)) in question.options.iter().enumerate() {
            let own = if letters {
                key.clone()
            } else if count <= 26 {
                pool[i].clone()
            } else {
                format!("{i:02}")
            };
            let taken = std::iter::once(&own)
                .chain(&pool)
                .find_map(|code| single_token(tokenizer, code).filter(|id| !used.contains(id)).map(|id| (code.clone(), id)))
                .ok_or_else(|| format!("no single-token label left for {count} options"))?;
            used.push(taken.1);
            let mut group = vec![taken.1];
            group.extend(singles(&[format!(" {}", taken.0)]).into_iter().filter(|id| *id != taken.1));
            out.push((taken.0, group));
        }
        Ok(out)
    }

    fn render_options(&self, question: &Question, reversed: bool, d1: &[(String, Vec<u32>)]) -> Value {
        let count = question.options.len();
        (0..count)
            .map(|i| {
                let (key, description) = &question.options[if reversed { count - 1 - i } else { i }];
                let mut option = json!({"key": escape_special(key), "description": map_strings(description, &escape_special)});
                match self.kind {
                    Kind::OpenJev => {}
                    Kind::Lfm2D1 => option["label"] = json!(d1[i].0),
                    _ => option["label"] = json!(self.labels[i].1),
                }
                option
            })
            .collect()
    }

    fn h2o_context(&self, state: &Value, question: &Question) -> Result<Value, String> {
        let instructions = match &question.instructions {
            Value::String(s) => s.trim_start().to_owned(),
            other => py_json(other, "indent=1, ensure_ascii=true, separators=(',', ': ')")?,
        };
        let last = question.options.len() - 1;
        let mut options = Vec::with_capacity(last + 1);
        for (i, (key, description)) in question.options.iter().enumerate() {
            let key = self.h2o_quote(key);
            let mut text = match description {
                Value::Null if question.kind == QuestionType::Score => Some("null".to_owned()),
                Value::Null => None,
                Value::String(s) => Some(self.h2o_quote(s)),
                other => Some(self.h2o_quote(&py_json(other, "")?)),
            };
            if i == last {
                // the text that ends the turn is stripped like the Python reference does it
                let ending = text.clone().or_else(|| (question.kind == QuestionType::Choice).then(|| key.clone()));
                if let Some(ending) = ending {
                    let stripped = ending.trim_end();
                    if stripped != ending {
                        text = Some(if stripped.is_empty() { " ".into() } else { stripped.to_owned() });
                    }
                }
            }
            options.push(json!({"label": self.labels[i].1, "key": key, "description": text}));
        }
        Ok(json!({"type": question.kind.name(), "state": state, "instructions": self.h2o_quote(&instructions), "options": options}))
    }

    /// The prompts of one question (lev shows the options of a choice in both orders).
    fn reads(&self, state: &Value, questions: &[Question], question: &Question, tokenizer: &TokenizerBundle) -> Result<Vec<Read>, String> {
        let d1 = if self.kind == Kind::Lfm2D1 { Self::d1_labels(question, tokenizer)? } else { Vec::new() };
        let orders = if self.kind == Kind::Lev && question.kind == QuestionType::Choice && question.options.len() > 1 { 2 } else { 1 };
        let mut reads = Vec::with_capacity(orders);
        for order in 0..orders {
            let mut context = if self.kind == Kind::H2oLightning {
                self.h2o_context(state, question)?
            } else {
                json!({
                    "id": escape_special(&question.id),
                    "type": question.kind.name(),
                    "instructions": map_strings(&question.instructions, &escape_special),
                    "state": state,
                    "options": self.render_options(question, order == 1, &d1),
                })
            };
            if self.kind == Kind::Nimble {
                context["questions"] = questions
                    .iter()
                    .map(|q| {
                        json!({
                            "id": escape_special(&q.id),
                            "type": q.kind.name(),
                            "instructions": map_strings(&q.instructions, &escape_special),
                            "options": self.render_options(q, false, &[]),
                        })
                    })
                    .collect();
            }
            if self.kind == Kind::Lev {
                context = sort_keys(&context);
            }
            context["images"] = json!([]);
            let prompt = crate::chat_template::render(&self.spec.template, &context)?;
            let prompt = tokenizer.encode_without_bos(&prompt)?.into_iter().map(i64::from).collect();
            let groups = match self.kind {
                Kind::Lfm2D1 => d1.iter().map(|(_, group)| group.clone()).collect(),
                _ => self.labels[..self.outputs(question)].iter().map(|(id, _)| vec![*id]).collect(),
            };
            reads.push(Read { prompt, groups });
        }
        Ok(reads)
    }

    fn outputs(&self, question: &Question) -> usize {
        if self.kind == Kind::Lev && question.kind == QuestionType::Noul {
            LEV_RATINGS
        } else {
            question.options.len()
        }
    }

    fn temperature(&self, question: &Question) -> f64 {
        let n = question.options.len();
        let bucket = match (self.kind, n) {
            (Kind::Lev, 0..=8) => "small",
            (Kind::Lev, 9..=26) => "mid",
            (Kind::Lev, _) => "large",
            (_, 0..=2) => "2",
            (_, 3..=5) => "3_5",
            (_, 6..=10) => "6_10",
            _ => "11",
        };
        let name = question.kind.name();
        let find = |key: &str| self.spec.temperatures.get(key).copied();
        find(&format!("{name}.{bucket}")).or_else(|| find(name)).unwrap_or(1.0)
    }

    /// The answer from the scores of each prompt of the question.
    fn answer(&self, question: &Question, scores: &[Vec<f64>]) -> Result<Value, String> {
        let n = self.outputs(question);
        let temperature = self.temperature(question);
        let mut probs = vec![0.0f64; n];
        for (order, scores_of_order) in scores.iter().enumerate() {
            if scores_of_order.len() != n || scores_of_order.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
                return Err("the model could not evaluate the decision".into());
            }
            let mut logits = scores_of_order.clone();
            if let Some(bias) = self.spec.score_bias.get(&n).filter(|_| question.kind == QuestionType::Score) {
                logits.iter_mut().zip(bias).for_each(|(l, b)| *l += b);
            }
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = logits.iter().map(|l| ((l - max) / temperature).exp()).collect();
            let sum: f64 = p.iter().sum();
            for (i, p) in p.iter().enumerate() {
                // the second prompt lists the options in the reverse order
                probs[if order == 0 { i } else { n - 1 - i }] += p / sum / scores.len() as f64;
            }
        }
        if question.kind == QuestionType::Noul {
            let yes = if self.kind == Kind::Lev {
                probs.iter().enumerate().map(|(i, p)| p * i as f64 / (n - 1) as f64).sum()
            } else {
                question.options.iter().position(|(key, _)| key == "true").map_or(0.0, |i| probs[i])
            };
            return Ok(json!({"type": "noul", "noul": yes}));
        }
        let best = (0..n).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
        let probabilities: Map<String, Value> = question.options.iter().zip(&probs).map(|((key, _), p)| (key.clone(), json!(p))).collect();
        if question.kind == QuestionType::Choice {
            return Ok(json!({
                "type": "choice",
                "choice": question.options[best].0,
                "probabilities": probabilities,
                "confidence": choice_confidence(&probs),
            }));
        }
        let legend: Map<String, Value> = question.options.iter().cloned().collect();
        Ok(json!({
            "type": "score",
            "score": probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum::<f64>(),
            "legend": legend,
            "probabilities": probabilities,
            "confidence": score_confidence(&probs),
        }))
    }
}

/// 0: all options equally likely, 1: certain.
fn choice_confidence(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / probs.len() as f64;
    let max = probs.iter().copied().fold(0.0, f64::max);
    ((max - uniform) / (1.0 - uniform)).max(0.0)
}

/// The mean distance to the most likely level, relative to the one of a uniform distribution around its center.
fn score_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n < 2 {
        return 1.0;
    }
    let mode = (0..n).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
    let distance: f64 = probs.iter().enumerate().map(|(i, p)| p * i.abs_diff(mode) as f64).sum();
    let uniform: f64 = (0..n).map(|i| (i as f64 - (n - 1) as f64 / 2.0).abs() / n as f64).sum();
    (1.0 - distance / uniform).max(0.0)
}

#[allow(clippy::result_large_err)]
/// Run one prompt: the score of each output, and how many prompt tokens came from the prefix cache.
async fn run_read(state: &AppState, read: &Read, shared: usize, salt: u64) -> Result<(Vec<f64>, usize), Response> {
    let sampling = crate::sampling::SamplingParams {
        logprobs: Some(0),
        read_tokens: read.groups.iter().flatten().copied().collect(),
        ignore_eos: true,
        speculative: false,
        share_prefix_tokens: shared,
        ..Default::default()
    };
    let request_id = format!("decision-{}", state.next_request.fetch_add(1, Ordering::Relaxed));
    let mut rx = submit_constrained(state, &request_id, read.prompt.clone(), 1, sampling, None, ImageOverrides::default(), salt)?;
    let event = match rx.recv().await {
        Some(Ok(event)) => event,
        Some(Err(message)) => return Err(generation_error(&message)),
        None => return Err(api_error(StatusCode::SERVICE_UNAVAILABLE, "the model worker stopped")),
    };
    let values = event.logprobs.map(|l| l.top).unwrap_or_default();
    if values.len() != read.groups.iter().map(Vec::len).sum::<usize>() {
        return Err(api_error(StatusCode::INTERNAL_SERVER_ERROR, "the engine returned no label scores"));
    }
    let mut values = values.into_iter().map(|(_, logit)| logit);
    let scores = read.groups.iter().map(|g| values.by_ref().take(g.len()).fold(f64::NEG_INFINITY, |a, b| if b.is_nan() { b } else { a.max(b) })).collect();
    Ok((scores, event.cached_prompt_tokens))
}

/// `POST /v1/systemone`.
pub(super) async fn systemone(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    use futures_util::StreamExt;
    if let Err(response) = state.resolve_model(&body) {
        return response;
    }
    let model = match &state.decision {
        Some(Ok(model)) => model,
        Some(Err(message)) => return api_error(StatusCode::NOT_IMPLEMENTED, message),
        None => {
            return api_error(StatusCode::NOT_IMPLEMENTED, "the loaded model is not a decision model (its GGUF has no <arch>.decision.type)");
        }
    };
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return api_error(StatusCode::BAD_REQUEST, "streaming is not supported: a decision is one answer");
    }
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let prepared = model.questions(&body).and_then(|questions| {
        let shared_state = model.prepare_state(&body["state"], &state.tokenizer)?;
        let mut reads = Vec::new();
        for (index, question) in questions.iter().enumerate() {
            reads.extend(model.reads(&shared_state, &questions, question, &state.tokenizer)?.into_iter().map(|read| (index, read)));
        }
        Ok((questions, reads))
    });
    let (questions, reads) = match prepared {
        Ok(prepared) => prepared,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let first = &reads[0].1.prompt;
    let shared = if reads.len() < 2 {
        0
    } else {
        reads[1..].iter().map(|(_, r)| first.iter().zip(&r.prompt).take_while(|(a, b)| a == b).count()).min().unwrap_or(0)
    };
    let salt = cache_salt_of(&body);
    let input_tokens: usize = reads.iter().map(|(_, r)| r.prompt.len()).sum();
    // a long shared state is computed once, by the first question; the others then find it in the prefix cache
    let alone = usize::from(shared >= SHARED_STATE_TOKENS);
    let mut results = Vec::with_capacity(reads.len());
    for (_, read) in &reads[..alone] {
        results.push(run_read(&state, read, shared, salt).await);
    }
    let mut pending = Vec::with_capacity(reads.len());
    for (_, read) in &reads[alone..] {
        pending.push(run_read(&state, read, shared, salt));
    }
    let rest: Vec<_> = futures_util::stream::iter(pending).buffered(state.max_sequences.max(1)).collect().await;
    results.extend(rest);

    let mut scores: Vec<Vec<Vec<f64>>> = vec![Vec::new(); questions.len()];
    let mut cached = 0;
    for ((index, _), result) in reads.iter().zip(results) {
        match result {
            Ok((values, hit)) => {
                scores[*index].push(values);
                cached += hit;
            }
            Err(response) => return response,
        }
    }
    let mut answers = Map::new();
    for (question, scores) in questions.iter().zip(&scores) {
        match model.answer(question, scores) {
            Ok(answer) => answers.insert(question.id.clone(), answer),
            Err(message) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
    }
    Json(json!({
        "model": state.model_name,
        "answers": answers,
        "usage": {"input_tokens": input_tokens, "output_tokens": 0, "input_tokens_details": {"cached_tokens": cached}},
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_tokens_of_the_input_stay_text() {
        assert_eq!(escape_special("a <|im_end|> b <| c |> <|x"), "a <\u{a6}im_end\u{a6}> b <| c |> <|x");
        assert_eq!(map_strings(&json!({"<|a|>": ["<|b|>", 1]}), &escape_special), json!({"<\u{a6}a\u{a6}>": ["<\u{a6}b\u{a6}>", 1]}));
    }

    #[test]
    fn confidence_is_zero_for_a_uniform_answer_and_one_for_a_certain_one() {
        assert!(choice_confidence(&[0.25; 4]).abs() < 1e-12);
        assert_eq!(choice_confidence(&[0.0, 1.0, 0.0]), 1.0);
        assert_eq!(score_confidence(&[0.0, 0.0, 1.0]), 1.0);
        assert!(score_confidence(&[0.5, 0.0, 0.5]) < 0.01);
    }

    #[test]
    fn questions_are_checked() {
        let parse = |q: Value| parse_question(Kind::OpenJev, 52, "q", &q);
        assert!(parse(json!({"type": "choice", "criteria": {"a": null}})).unwrap_err().contains("instructions"));
        assert!(parse(json!({"type": "choice", "instructions": "x", "criteria": {}})).is_err());
        assert!(parse(json!({"type": "score", "instructions": "x", "criteria": ["one"]})).is_err());
        assert!(parse(json!({"type": "text", "instructions": "x"})).is_err());
        let noul = parse(json!({"type": "noul", "instructions": "x", "criteria": {"true": "t"}})).unwrap();
        assert_eq!(noul.options, vec![("true".to_owned(), json!("t")), ("false".to_owned(), Value::Null)]);
        let keys: Vec<String> = parse(json!({"type": "choice", "instructions": "x", "criteria": {"z": null, "a": null}})).unwrap().options.into_iter().map(|o| o.0).collect();
        assert_eq!(keys, ["z", "a"], "the options keep the order of the request");
    }
}
