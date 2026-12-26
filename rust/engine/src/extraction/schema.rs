//! Schema parsing and prompt construction, mirroring `gliner2` 2.2.2:
//! `Schema.from_dict` (pydantic-validated) + `SchemaTransformer._transform_record`
//! with the span architecture. Character offsets are Python string indices
//! (Unicode scalar values), which for Rust `&str` indexing by `char` count is
//! made explicit in `Word` below (start/end are char indices, not bytes).
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default)]
pub struct FieldSpec {
    pub name: String,
    pub dtype: String, // "list" | "str"
    pub choices: Option<Vec<String>>,
    pub description: Option<String>,
    pub threshold: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct StructureSpec {
    pub name: String,
    pub fields: Vec<FieldSpec>,
}

#[derive(Clone, Debug, Default)]
pub struct EntitySpec {
    pub name: String,
    pub description: Option<String>,
    pub dtype: String,
    pub threshold: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct RelationSpec {
    pub name: String,
    pub description: Option<String>,
    pub threshold: Option<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct ClassSpec {
    pub task: String,
    pub labels: Vec<String>,
    pub label_descriptions: HashMap<String, String>,
    pub multi_label: bool,
    pub cls_threshold: f32,
    pub top_k: Option<usize>,
    pub class_act: Option<String>,
    pub prompt: Option<String>,
    pub examples: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct AttributeGroupSpec {
    pub labels: Vec<String>,
    pub multi_label: bool,
    pub threshold: f32,
    pub applies_to: Option<Vec<String>>,
    pub qualify_labels: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ParsedSchema {
    pub entities: Vec<EntitySpec>,
    pub entity_order: Vec<String>,
    pub attributes: HashMap<String, AttributeGroupSpec>, // group name -> spec
    pub attr_prompt_labels: HashMap<String, String>,     // label -> prompt label
    pub attr_labels: HashSet<String>,                    // prompt labels
    pub structures: Vec<StructureSpec>,
    pub relations: Vec<RelationSpec>,
    pub relation_order: Vec<String>,
    pub classifications: Vec<ClassSpec>,
}

fn err(msg: impl Into<String>) -> String { msg.into() }

fn as_obj<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, String> {
    v.as_object().ok_or_else(|| err(format!("{what} must be an object")))
}

fn check_threshold(v: &Value, what: &str) -> Result<f32, String> {
    let f = v.as_f64().ok_or_else(|| err(format!("{what} threshold must be a number")))?;
    if !(0.0..=1.0).contains(&f) {
        return Err(format!("{what} threshold must be 0-1, got {f}"));
    }
    Ok(f as f32)
}

fn names_list(v: &Value, what: &str) -> Result<Vec<String>, String> {
    match v {
        Value::Array(a) => {
            let mut out = Vec::new();
            for x in a {
                let s = x.as_str().ok_or_else(|| err(format!("{what} names must be strings")))?;
                if s.trim().is_empty() {
                    return Err(format!("{what} names cannot be empty strings"));
                }
                out.push(s.to_owned());
            }
            if out.is_empty() {
                return Err(format!("{what} cannot be empty"));
            }
            let mut seen = HashSet::new();
            for n in &out {
                if !seen.insert(n.clone()) {
                    return Err(format!("{what} names must be unique"));
                }
            }
            Ok(out)
        }
        Value::Object(m) => {
            if m.is_empty() {
                return Err(format!("{what} cannot be empty"));
            }
            let mut out = Vec::new();
            for k in m.keys() {
                if k.trim().is_empty() {
                    return Err(format!("{what} names cannot be empty strings"));
                }
                out.push(k.clone());
            }
            Ok(out)
        }
        _ => Err(format!("{what} must be a list or an object")),
    }
}

pub fn parse_schema(v: &Value) -> Result<ParsedSchema, String> {
    let root = as_obj(v, "schema")?;
    for key in root.keys() {
        if !["entities", "structures", "classifications", "relations", "entity_attributes"].contains(&key.as_str()) {
            return Err(format!("unknown schema key {key:?}; allowed: entities, structures, classifications, relations, entity_attributes"));
        }
    }
    let mut out = ParsedSchema::default();
    // Entities
    if let Some(ev) = root.get("entities") {
        if ev.is_null() {
            // pydantic: entities: null is "not provided" only if other sections exist
        } else {
            let names = names_list(ev, "entities")?;
            for name in &names {
                let mut spec = EntitySpec { name: name.clone(), dtype: "list".into(), ..Default::default() };
                if let Some(cfg) = ev.as_object().and_then(|m| m.get(name)) {
                    match cfg {
                        Value::String(s) => spec.description = Some(s.clone()),
                        Value::Object(m) => {
                            for k in m.keys() {
                                if !["description", "dtype", "threshold"].contains(&k.as_str()) {
                                    return Err(format!("entities.{name}: unknown key {k:?}"));
                                }
                            }
                            if let Some(d) = m.get("description") {
                                spec.description = Some(d.as_str().ok_or_else(|| err(format!("entities.{name}.description must be text")))?.to_owned());
                            }
                            if let Some(d) = m.get("dtype") {
                                let ds = d.as_str().ok_or_else(|| err(format!("entities.{name}.dtype must be \"str\" or \"list\"")))?;
                                if !matches!(ds, "str" | "list") {
                                    return Err(format!("entities.{name}.dtype must be \"str\" or \"list\""));
                                }
                                spec.dtype = ds.to_owned();
                            }
                            if let Some(t) = m.get("threshold").filter(|x| !x.is_null()) {
                                spec.threshold = Some(check_threshold(t, &format!("entities.{name}"))?);
                            }
                        }
                        _ => {}
                    }
                }
                out.entity_order.push(name.clone());
                out.entities.push(spec);
            }
        }
    }
    // Entity attributes
    if let Some(av) = root.get("entity_attributes") {
        if !av.is_null() {
            if !root.contains_key("entities") || root.get("entities").is_none_or(Value::is_null) {
                return Err("entity_attributes requires entities".into());
            }
            let groups = as_obj(av, "entity_attributes")?;
            let content: HashSet<String> = out.entity_order.iter().cloned().collect();
            let mut seen_label: HashMap<String, String> = HashMap::new();
            for (gname, gval) in groups {
                if gname.is_empty() || ["text", "confidence", "start", "end"].contains(&gname.as_str()) {
                    return Err(format!("invalid attribute group name {gname:?}"));
                }
                let g = as_obj(gval, "entity_attributes group")?;
                for k in g.keys() {
                    if !["labels", "multi_label", "threshold", "applies_to", "qualify_labels"].contains(&k.as_str()) {
                        return Err(format!("entity_attributes.{gname}: unknown key {k:?}"));
                    }
                }
                let labels_v = g.get("labels").ok_or_else(|| err(format!("entity_attributes.{gname}.labels is required")))?;
                let labels_arr = labels_v.as_array().ok_or_else(|| err(format!("entity_attributes.{gname}.labels must be a list")))?;
                if labels_arr.is_empty() {
                    return Err(format!("entity_attributes.{gname} has no labels"));
                }
                let mut labels = Vec::new();
                let mut group_seen = HashSet::new();
                for l in labels_arr {
                    let s = l.as_str().ok_or_else(|| err(format!("entity_attributes.{gname} labels must be strings")))?;
                    if s.trim().is_empty() {
                        return Err(format!("entity_attributes.{gname} has an empty label"));
                    }
                    if !group_seen.insert(s.to_owned()) {
                        return Err(format!("label {s:?} is duplicated within group {gname:?}"));
                    }
                    if let Some(prev) = seen_label.get(s) {
                        return Err(format!("label {s:?} is in both {prev:?} and {gname:?}"));
                    }
                    seen_label.insert(s.to_owned(), gname.clone());
                    labels.push(s.to_owned());
                }
                let multi_label = g.get("multi_label").and_then(Value::as_bool).unwrap_or(false);
                let threshold = match g.get("threshold") {
                    Some(t) if !t.is_null() => check_threshold(t, &format!("entity_attributes.{gname}"))?,
                    _ => 0.5,
                };
                let applies_to = match g.get("applies_to") {
                    Some(Value::Array(a)) => {
                        let mut v = Vec::new();
                        for x in a {
                            let s = x.as_str().ok_or_else(|| err("applies_to must be strings"))?;
                            if !content.contains(s) {
                                return Err(format!("attribute group {gname:?} applies to unknown entity {s:?}"));
                            }
                            v.push(s.to_owned());
                        }
                        Some(v)
                    }
                    _ => None,
                };
                let qualify = g.get("qualify_labels").and_then(Value::as_bool).unwrap_or(false);
                out.attributes.insert(gname.clone(), AttributeGroupSpec {
                    labels, multi_label, threshold, applies_to, qualify_labels: qualify,
                });
            }
            // prompt labels (builder order: groups in insertion order)
            for (gname, g) in &out.attributes {
                for label in &g.labels {
                    let prompt = if g.qualify_labels { format!("{gname}: {label}") } else { label.clone() };
                    out.attr_prompt_labels.insert(label.clone(), prompt.clone());
                    out.attr_labels.insert(prompt);
                }
            }
            let collisions: Vec<&String> = out.attr_labels.iter().filter(|l| content.contains(*l)).collect();
            if !collisions.is_empty() {
                return Err(format!("attribute labels collide with entity labels: {collisions:?}; use qualify_labels=true"));
            }
        }
    }
    // Structures
    if let Some(sv) = root.get("structures") {
        if !sv.is_null() {
            let structs = as_obj(sv, "structures")?;
            if structs.is_empty() {
                return Err("structures dict cannot be empty".into());
            }
            for (sname, sval) in structs {
                if sname.trim().is_empty() {
                    return Err("structure names cannot be empty strings".into());
                }
                let so = as_obj(sval, "structure")?;
                for k in so.keys() {
                    if !["fields", "mode", "anchor", "occurrence_policy"].contains(&k.as_str()) {
                        return Err(format!("structures.{sname}: unknown key {k:?}"));
                    }
                }
                if so.contains_key("mode") && !so.get("mode").is_none_or(Value::is_null) {
                    return Err(format!("structures.{sname}.mode is not supported by the span architecture (only legacy structures)"));
                }
                let fields_v = so.get("fields").ok_or_else(|| err(format!("structures.{sname}.fields is required")))?;
                let fields_arr = fields_v.as_array().ok_or_else(|| err(format!("structures.{sname}.fields must be a list")))?;
                if fields_arr.is_empty() {
                    return Err(format!("structures.{sname}.fields must have at least one field"));
                }
                let mut fields = Vec::new();
                for fv in fields_arr {
                    let fo = as_obj(fv, "field")?;
                    for k in fo.keys() {
                        if !["name", "dtype", "choices", "description", "threshold", "cardinality", "exclusive"].contains(&k.as_str()) {
                            return Err(format!("field {k:?} is unknown for structures.{sname}"));
                        }
                    }
                    let name = fo.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())
                        .ok_or_else(|| err(format!("structures.{sname} field requires a non-empty name")))?.to_owned();
                    let mut spec = FieldSpec { name, dtype: "list".into(), ..Default::default() };
                    if let Some(d) = fo.get("dtype") {
                        let ds = d.as_str().ok_or_else(|| err("field dtype must be \"str\" or \"list\""))?;
                        if !matches!(ds, "str" | "list") {
                            return Err("field dtype must be \"str\" or \"list\"".into());
                        }
                        spec.dtype = ds.to_owned();
                    }
                    if let Some(c) = fo.get("choices").filter(|x| !x.is_null()) {
                        let arr = c.as_array().ok_or_else(|| err("field choices must be a list"))?;
                        if arr.is_empty() {
                            return Err("choices must contain at least one option".into());
                        }
                        let mut v = Vec::new();
                        for x in arr {
                            v.push(x.as_str().ok_or_else(|| err("choices must be strings"))?.to_owned());
                        }
                        spec.choices = Some(v);
                    }
                    if let Some(d) = fo.get("description") {
                        spec.description = Some(d.as_str().ok_or_else(|| err("field description must be text"))?.to_owned());
                    }
                    if let Some(t) = fo.get("threshold").filter(|x| !x.is_null()) {
                        spec.threshold = Some(check_threshold(t, "field")?);
                    }
                    if fo.contains_key("cardinality") || fo.contains_key("exclusive") {
                        // Record-only options are ignored by the span architecture, as in the package.
                    }
                    fields.push(spec);
                }
                out.structures.push(StructureSpec { name: sname.clone(), fields });
            }
        }
    }
    // Classifications
    if let Some(cv) = root.get("classifications") {
        if !cv.is_null() {
            let arr = cv.as_array().ok_or_else(|| err("classifications must be a list"))?;
            if arr.is_empty() {
                return Err("classifications list cannot be empty".into());
            }
            let mut tasks_seen = HashSet::new();
            for (idx, item) in arr.iter().enumerate() {
                let io = as_obj(item, "classification")?;
                for k in io.keys() {
                    if !["task", "labels", "multi_label", "cls_threshold", "top_k", "class_act", "prompt", "examples"].contains(&k.as_str()) {
                        return Err(format!("classifications[{idx}]: unknown key {k:?}"));
                    }
                }
                let task = io.get("task").and_then(Value::as_str).filter(|s| !s.is_empty())
                    .ok_or_else(|| err(format!("classifications[{idx}].task is required")))?.to_owned();
                if !tasks_seen.insert(task.clone()) {
                    return Err("classification task names must be unique".into());
                }
                let labels_v = io.get("labels").ok_or_else(|| err(format!("classifications[{idx}].labels is required")))?;
                let (labels, descs) = match labels_v {
                    Value::Array(a) => {
                        if a.len() < 2 {
                            return Err("Classification labels must contain at least 2 labels (field: labels)".into());
                        }
                        let mut v = Vec::new();
                        let mut seen = HashSet::new();
                        for x in a {
                            let s = x.as_str().ok_or_else(|| err("labels must be strings"))?;
                            if s.trim().is_empty() {
                                return Err("labels cannot be empty strings".into());
                            }
                            if !seen.insert(s.to_owned()) {
                                return Err("labels must be unique".into());
                            }
                            v.push(s.to_owned());
                        }
                        (v, HashMap::new())
                    }
                    Value::Object(m) => {
                        if m.len() < 2 {
                            return Err("Classification labels must contain at least 2 labels (field: labels)".into());
                        }
                        let mut v = Vec::new();
                        let mut d = HashMap::new();
                        for (k2, v2) in m {
                            if k2.trim().is_empty() {
                                return Err("labels cannot be empty strings".into());
                            }
                            v.push(k2.clone());
                            d.insert(k2.clone(), v2.as_str().unwrap_or("").to_owned());
                        }
                        (v, d)
                    }
                    _ => return Err("labels must be a list or an object".into()),
                };
                let multi_label = io.get("multi_label").and_then(Value::as_bool).unwrap_or(false);
                let cls_threshold = match io.get("cls_threshold") {
                    Some(t) if !t.is_null() => check_threshold(t, "classification")?,
                    _ => 0.5,
                };
                let top_k = match io.get("top_k") {
                    Some(t) if !t.is_null() => {
                        let n = t.as_u64().filter(|&n| n >= 1).ok_or_else(|| err("top_k must be >= 1"))?;
                        Some(n as usize)
                    }
                    _ => None,
                };
                let class_act = io.get("class_act").and_then(Value::as_str).map(str::to_owned);
                if let Some(act) = &class_act {
                    if !matches!(act.as_str(), "auto" | "sigmoid" | "softmax") {
                        return Err(format!("class_act must be auto, sigmoid or softmax, got {act:?}"));
                    }
                }
                let prompt = io.get("prompt").and_then(Value::as_str).map(str::to_owned);
                let mut examples = Vec::new();
                if let Some(ex) = io.get("examples").filter(|x| !x.is_null()) {
                    let ea = ex.as_array().ok_or_else(|| err("examples must be a list of pairs"))?;
                    for pair in ea {
                        let pa = pair.as_array().ok_or_else(|| err("each example must be a pair"))?;
                        if pa.len() != 2 {
                            return Err("each example must be [input, label]".into());
                        }
                        examples.push((
                            pa[0].as_str().ok_or_else(|| err("example input must be text"))?.to_owned(),
                            pa[1].as_str().ok_or_else(|| err("example label must be text"))?.to_owned(),
                        ));
                    }
                }
                out.classifications.push(ClassSpec {
                    task, labels, label_descriptions: descs, multi_label, cls_threshold,
                    top_k, class_act, prompt, examples,
                });
            }
        }
    }
    // Relations
    if let Some(rv) = root.get("relations") {
        if !rv.is_null() {
            let names = names_list(rv, "relations")?;
            for name in &names {
                let mut spec = RelationSpec { name: name.clone(), ..Default::default() };
                if let Some(cfg) = rv.as_object().and_then(|m| m.get(name)) {
                    match cfg {
                        Value::String(s) => spec.description = Some(s.clone()),
                        Value::Object(m) => {
                            for k in m.keys() {
                                if !["description", "threshold"].contains(&k.as_str()) {
                                    return Err(format!("relations.{name}: unknown key {k:?}"));
                                }
                            }
                            if let Some(d) = m.get("description") {
                                spec.description = Some(d.as_str().ok_or_else(|| err("relation description must be text"))?.to_owned());
                            }
                            if let Some(t) = m.get("threshold").filter(|x| !x.is_null()) {
                                spec.threshold = Some(check_threshold(t, &format!("relations.{name}"))?);
                            }
                        }
                        _ => {}
                    }
                }
                out.relation_order.push(name.clone());
                out.relations.push(spec);
            }
        }
    }
    if out.entities.is_empty() && out.structures.is_empty() && out.classifications.is_empty() && out.relations.is_empty() {
        return Err("at least one of entities, structures, classifications, or relations must be provided".into());
    }
    Ok(out)
}

/// Word token with char (Unicode scalar) offsets into the caller text.
#[derive(Clone, Debug)]
pub struct Word {
    pub token: String,
    pub start: usize,
    pub end: usize,
}

fn is_word_char(c: char) -> bool {
    // Python regex \w (unicode) + combining marks (category M*) + ZWNJ/ZWJ.
    // Rust char::is_alphanumeric + '_' covers letters/numbers; marks are
    // approximated by the Unicode ranges Python's unicodedata reports for M*.
    c.is_alphanumeric() || c == '_' || c == '\u{200c}' || c == '\u{200d}'
        || ('\u{300}'..='\u{36f}').contains(&c)
        || ('\u{483}'..='\u{489}').contains(&c)
        || ('\u{591}'..='\u{5bd}').contains(&c)
        || ('\u{610}'..='\u{61a}').contains(&c)
        || ('\u{64b}'..='\u{65f}').contains(&c)
        || c == '\u{20e5}' || ('\u{20d0}'..='\u{20f0}').contains(&c)
        || ('\u{fe20}'..='\u{fe2f}').contains(&c)
}

fn lower_word(s: &str) -> String {
    // Python str.lower() is close to Rust to_lowercase for almost all input;
    // only the token value is lowered, offsets stay on the original text.
    s.to_lowercase()
}

/// WhitespaceTokenSplitter (gliner2/processing/word_splitter.py), char-indexed.
pub fn split_words(text: &str, lower: bool) -> Vec<Word> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let slice = |a: usize, b: usize| -> String { chars[a..b].iter().collect() };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        // URL: https?://\S+ or www\.\S+
        let rest: String = chars[i..].iter().collect();
        let lower_rest = rest.to_lowercase();
        let is_url = (lower_rest.starts_with("https://") && rest.len() > 8)
            || (lower_rest.starts_with("http://") && rest.len() > 7)
            || (lower_rest.starts_with("www.") && rest.len() > 4);
        if is_url {
            let mut end = i;
            while end < n && !chars[end].is_whitespace() {
                end += 1;
            }
            let tok = slice(i, end);
            out.push(Word { token: if lower { lower_word(&tok) } else { tok }, start, end });
            i = end;
            continue;
        }
        // Email: [a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,} (case-insensitive)
        {
            let mut j = i;
            while j < n && (chars[j].is_ascii_alphanumeric() || matches!(chars[j], '.' | '_' | '%' | '+' | '-')) {
                j += 1;
            }
            if j > i && j < n && chars[j] == '@' {
                let mut k = j + 1;
                while k < n && (chars[k].is_ascii_alphanumeric() || matches!(chars[k], '.' | '-')) {
                    k += 1;
                }
                // pattern needs \.[a-z]{2,} at the end; take the longest match
                let mut m = k;
                while m > j + 1 {
                    // backtrack: find last '.' followed by >=2 letters to end
                    let mut p = m - 1;
                    let mut found = None;
                    while p > j + 1 {
                        if chars[p] == '.' {
                            let tail = &chars[p + 1..m];
                            if tail.len() >= 2 && tail.iter().all(|c| c.is_ascii_alphabetic()) {
                                found = Some(m);
                            }
                            break;
                        }
                        p -= 1;
                    }
                    if found.is_some() {
                        break;
                    }
                    m -= 1;
                }
                if m > j + 1 && m <= k {
                    // validate the suffix after last dot has >= 2 letters and ends at m
                    let tok = slice(i, m);
                    if tok.len() > 2 {
                        out.push(Word { token: if lower { lower_word(&tok) } else { tok }, start: i, end: m });
                        i = m;
                        continue;
                    }
                }
            }
        }
        // @mention: @[a-z0-9_]+
        if chars[i] == '@' && i + 1 < n && (chars[i + 1].is_ascii_alphanumeric() || chars[i + 1] == '_') {
            let mut end = i + 1;
            while end < n && (chars[end].is_ascii_alphanumeric() || chars[end] == '_') {
                end += 1;
            }
            let tok = slice(i, end);
            out.push(Word { token: if lower { lower_word(&tok) } else { tok }, start, end });
            i = end;
            continue;
        }
        // Word run: \w+ (?:[-_]\w+)*
        if is_word_char(chars[i]) {
            let mut end = i;
            while end < n && is_word_char(chars[end]) {
                end += 1;
            }
            loop {
                if end < n && (chars[end] == '-' || chars[end] == '_') {
                    let mut nxt = end + 1;
                    if nxt < n && is_word_char(chars[nxt]) {
                        while nxt < n && is_word_char(chars[nxt]) {
                            nxt += 1;
                        }
                        end = nxt;
                        continue;
                    }
                }
                break;
            }
            let tok = slice(i, end);
            out.push(Word { token: if lower { lower_word(&tok) } else { tok }, start, end });
            i = end;
            continue;
        }
        // \S single char
        out.push(Word { token: chars[i].to_string(), start: i, end: i + 1 });
        i += 1;
    }
    out
}

/// `_[normalize_text]`: empty -> ".", else append "." unless ends with . ! ?
pub fn normalize_text(text: &str) -> String {
    if text.is_empty() {
        return ".".to_owned();
    }
    if text.ends_with(['.', '!', '?']) {
        text.to_owned()
    } else {
        format!("{text}.")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TaskKind {
    Structure,
    Entities,
    Relation,
    Classification,
}

#[derive(Clone, Debug)]
pub struct PromptTask {
    pub kind: TaskKind,
    pub schema_name: String,          // schema_tokens[2] before " [DESCRIPTION] "
    pub display_name: String,         // relation display name (with ": desc")
    pub schema_tokens: Vec<String>,   // "(" "[P]" prompt "(" marker field ... ")" ")"
    pub fields: Vec<String>,
}

fn transform_schema(parent: &str, fields: &[String], child: &str, prompt_desc: Option<&str>,
                    examples: &[(String, String)], descs: &[(String, String)]) -> Vec<String> {
    let mut prompt_str = parent.to_owned();
    if let Some(p) = prompt_desc {
        prompt_str = format!("{parent}: {p}");
    }
    for (label, desc) in descs {
        if fields.iter().any(|f| f == label) {
            prompt_str.push_str(&format!(" [DESCRIPTION] {label}: {desc}"));
        }
    }
    for (inp, out_s) in examples {
        if fields.iter().any(|f| f == out_s) {
            prompt_str.push_str(&format!(" [EXAMPLE] {inp} [OUTPUT] {out_s}"));
        }
    }
    let mut tokens = vec!["(".to_owned(), "[P]".to_owned(), prompt_str, "(".to_owned()];
    for f in fields {
        tokens.push(child.to_owned());
        tokens.push(f.clone());
    }
    tokens.push(")".to_owned());
    tokens.push(")".to_owned());
    tokens
}

/// Builds the span task list in inference order: structures, entities, relations, classifications.
pub fn build_tasks(s: &ParsedSchema) -> Vec<PromptTask> {
    let mut tasks = Vec::new();
    // Structures grouped by parent (schema has unique names already).
    for st in &s.structures {
        let fields: Vec<String> = st.fields.iter().map(|f| f.name.clone()).collect();
        let descs: Vec<(String, String)> = st.fields.iter()
            .filter_map(|f| f.description.as_ref().map(|d| (f.name.clone(), d.clone()))).collect();
        tasks.push(PromptTask {
            kind: TaskKind::Structure,
            schema_name: st.name.clone(),
            display_name: st.name.clone(),
            schema_tokens: transform_schema(&st.name, &fields, "[C]", None, &[], &descs),
            fields,
        });
    }
    // Entities (plus attribute prompt labels, sorted like the builder's setdefault loop:
    // `for label in sorted(attribute_labels)`).
    if !s.entities.is_empty() || !s.attr_labels.is_empty() {
        let mut fields: Vec<String> = s.entities.iter().map(|e| e.name.clone()).collect();
        let mut extra: Vec<String> = s.attr_labels.iter().cloned().collect();
        extra.sort();
        fields.extend(extra);
        let descs: Vec<(String, String)> = s.entities.iter()
            .filter_map(|e| e.description.as_ref().map(|d| (e.name.clone(), d.clone()))).collect();
        tasks.push(PromptTask {
            kind: TaskKind::Entities,
            schema_name: "entities".into(),
            display_name: "entities".into(),
            schema_tokens: transform_schema("entities", &fields, "[E]", None, &[], &descs),
            fields,
        });
    }
    // Relations
    for rel in &s.relations {
        let fields = vec!["head".to_owned(), "tail".to_owned()];
        let toks = transform_schema(&rel.name, &fields, "[R]", rel.description.as_deref(), &[], &[]);
        tasks.push(PromptTask {
            kind: TaskKind::Relation,
            schema_name: rel.name.clone(),
            display_name: toks[2].clone(),
            schema_tokens: toks,
            fields,
        });
    }
    // Classifications. Inference example_mode is always "both", so descriptions
    // and examples are rendered (in the given order).
    for c in &s.classifications {
        let descs: Vec<(String, String)> = c.labels.iter()
            .filter_map(|l| c.label_descriptions.get(l).map(|d| (l.clone(), d.clone()))).collect();
        let toks = transform_schema(&c.task, &c.labels, "[L]", c.prompt.as_deref(), &c.examples, &descs);
        tasks.push(PromptTask {
            kind: TaskKind::Classification,
            schema_name: c.task.clone(),
            display_name: c.task.clone(),
            schema_tokens: toks,
            fields: c.labels.clone(),
        });
    }
    tasks
}

/// Classification prefix tokens for choice fields (before the text tokens), or empty.
pub fn classification_prefix(s: &ParsedSchema) -> Vec<String> {
    let mut prefix = Vec::new();
    for st in &s.structures {
        let cls_fields: Vec<&FieldSpec> = st.fields.iter().filter(|f| f.choices.is_some()).collect();
        if cls_fields.is_empty() {
            continue;
        }
        let mut inner: Vec<String> = Vec::new();
        for f in cls_fields {
            inner.push(f.name.clone());
            inner.push("(".to_owned());
            for (i, c) in f.choices.as_ref().unwrap().iter().enumerate() {
                if i > 0 {
                    inner.push("|".to_owned());
                }
                inner.push(c.clone());
            }
            inner.push(")".to_owned());
            inner.push(",".to_owned());
        }
        if inner.last() == Some(&",".to_string()) {
            inner.pop();
        }
        prefix.push("(".to_owned());
        prefix.push(format!("{}:", st.name));
        prefix.extend(inner);
        prefix.push(")".to_owned());
    }
    prefix
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splitter_matches_examples() {
        let w = split_words("Alice Smith works for Acme Corp.", true);
        assert_eq!(w.iter().map(|x| x.token.as_str()).collect::<Vec<_>>(), vec!["alice", "smith", "works", "for", "acme", "corp", "."]);
        assert_eq!(w[0].start, 0);
        assert_eq!(w[4].start, 22);
        assert_eq!(w[5].end, 31);
        let w = split_words("don't stop", true);
        assert_eq!(w.iter().map(|x| x.token.as_str()).collect::<Vec<_>>(), vec!["don", "'", "t", "stop"]);
        let w = split_words("a-b_c d", true);
        assert_eq!(w[0].token, "a-b_c");
        let w = split_words("mail me at bob@example.com please", true);
        assert!(w.iter().any(|x| x.token == "bob@example.com"), "{w:?}");
        let w = split_words("İstanbul café", true);
        assert_eq!(w[0].start, 0);
        assert_eq!(w[1].start, 9);
    }
    #[test]
    fn schema_parse_rejects_unknown() {
        assert!(parse_schema(&serde_json::json!({"entites": ["person"]})).is_err());
        assert!(parse_schema(&serde_json::json!({"entities": ["person"]})).is_ok());
        assert!(parse_schema(&serde_json::json!({"entities": []})).is_err());
        assert!(parse_schema(&serde_json::json!({})).is_err());
    }
}
