//! Inference pipeline: prompt assembly, encoder + heads, span/classification
//! decoding, long-text chunking and merging. Mirrors `gliner2` 2.2.2 span path.
use super::schema::*;
use super::types::*;
use serde_json::{json, Value};
use std::collections::HashMap;

pub struct Assembled {
    pub input_ids: Vec<u32>,
    pub text_word_first: Vec<usize>,
    /// Per task: subword positions of [P] and field markers.
    pub special_positions: Vec<Vec<usize>>,
    pub word_starts: Vec<usize>,
    pub word_ends: Vec<usize>,
    pub text_len: usize,
    /// Token strings of (prefix ++ text) words, lowercased, for choice lookup.
    pub text_tokens: Vec<String>,
    pub prefix_len: usize,
}

fn tokenize_word(model: &ExtractionModel, word: &str, cache: &mut HashMap<String, Vec<u32>>) -> Result<Vec<u32>, String> {
    if let Some(v) = cache.get(word) {
        return Ok(v.clone());
    }
    let enc = model.tokenizer.encode(word, false).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = enc.get_ids().to_vec();
    cache.insert(word.to_owned(), ids.clone());
    Ok(ids)
}

pub fn assemble(model: &ExtractionModel, text: &str, _parsed: &ParsedSchema, tasks: &[PromptTask], prefix: &[String], max_words: Option<usize>) -> Result<Assembled, String> {
    let model_text = normalize_text(text);
    let caller_len = text.chars().count();
    let mut words: Vec<Word> = split_words(&model_text, true);
    for w in &mut words {
        w.end = w.end.min(caller_len);
    }
    if let Some(m) = max_words {
        words.truncate(m);
    }
    let word_starts: Vec<usize> = words.iter().map(|w| w.start).collect();
    let word_ends: Vec<usize> = words.iter().map(|w| w.end).collect();
    let mut text_tokens: Vec<String> = prefix.to_vec();
    text_tokens.extend(words.iter().map(|w| w.token.clone()));
    let prefix_len = prefix.len();

    // combined = concat(schema_tokens + [SEP_STRUCT]) minus last, then [SEP_TEXT], then text tokens
    let mut combined: Vec<String> = Vec::new();
    for t in tasks {
        combined.extend(t.schema_tokens.iter().cloned());
        combined.push("[SEP_STRUCT]".to_owned());
    }
    if !combined.is_empty() {
        combined.pop();
    }
    combined.push("[SEP_TEXT]".to_owned());
    combined.extend(text_tokens.clone());

    let num_schemas = tasks.len();
    let mut marker_orig: std::collections::HashSet<usize> = std::collections::HashSet::new();
    {
        let mut offset = 0usize;
        for t in tasks {
            let len = t.schema_tokens.len();
            if len > 1 {
                marker_orig.insert(offset + 1);
            }
            let mut idx = 4usize;
            while idx < len.saturating_sub(2) {
                marker_orig.insert(offset + idx);
                idx += 2;
            }
            offset += len + 1;
        }
    }

    let mut cache: HashMap<String, Vec<u32>> = HashMap::new();
    for tok in ["[SEP_STRUCT]", "[SEP_TEXT]", "[P]", "[C]", "[E]", "[R]", "[L]", "[EXAMPLE]", "[OUTPUT]", "[DESCRIPTION]", "(", ")", ",", "|"] {
        // Pre-warm the cache (results ignored; failures surface when the token is used below).
        let _warm = tokenize_word(model, tok, &mut cache);
    }

    let mut subwords: Vec<u32> = Vec::new();
    let mut text_word_first: Vec<usize> = Vec::new();
    let mut special_positions: Vec<Vec<usize>> = vec![Vec::new(); num_schemas];
    let mut current_schema = 0usize;
    let mut found_sep = false;
    let text_schema_idx = num_schemas;
    for (orig_idx, token) in combined.iter().enumerate() {
        let (seg_schema, is_text) = if token == "[SEP_TEXT]" {
            found_sep = true;
            (text_schema_idx, false)
        } else if !found_sep {
            let s = current_schema;
            if token == "[SEP_STRUCT]" {
                current_schema += 1;
            }
            (s, false)
        } else {
            (text_schema_idx, true)
        };
        let sub_pos = subwords.len();
        let ids = tokenize_word(model, token, &mut cache)?;
        subwords.extend_from_slice(&ids);
        if is_text {
            text_word_first.push(sub_pos);
        } else if !found_sep && seg_schema != text_schema_idx && seg_schema < num_schemas && marker_orig.contains(&orig_idx) {
            special_positions[seg_schema].push(sub_pos);
        }
    }
    let text_len = text_word_first.len();
    Ok(Assembled {
        input_ids: subwords,
        text_word_first,
        special_positions,
        word_starts,
        word_ends,
        text_len,
        text_tokens,
        prefix_len,
    })
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) }
}

pub struct Options {
    pub threshold: f32,
    pub overlap_policy: Option<String>,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { threshold: 0.5, overlap_policy: None, chunk_size: 384, chunk_overlap: 64 }
    }
}

#[derive(Clone)]
struct RawSpan {
    text: String,
    conf: f32,
    start: usize,
    end: usize,
}

fn finalize(raw: Vec<RawSpan>, dtype_list: bool, policy: &Option<String>) -> Vec<RawSpan> {
    let mut spans = raw;
    match policy.as_deref() {
        None => {
            spans.sort_by(|a, b| b.conf.total_cmp(&a.conf));
            let mut kept: Vec<RawSpan> = Vec::new();
            for c in spans {
                if kept.iter().any(|e| c.start < e.end && e.start < c.end) {
                    continue;
                }
                kept.push(c);
            }
            spans = kept;
        }
        Some(p) => {
            spans = resolve_overlaps(spans, p);
        }
    }
    if !dtype_list {
        spans.truncate(1);
    }
    spans
}

fn resolve_overlaps(mut spans: Vec<RawSpan>, policy: &str) -> Vec<RawSpan> {
    // Rank: -conf, start, end, index; collapse exact duplicates to best.
    let mut indexed: Vec<(usize, RawSpan)> = spans.drain(..).enumerate().collect();
    indexed.sort_by(|a, b| a.1.conf.total_cmp(&b.1.conf).reverse().then(a.1.start.cmp(&b.1.start)).then(a.1.end.cmp(&b.1.end)).then(a.0.cmp(&b.0)));
    let mut seen = std::collections::HashSet::new();
    let mut distinct: Vec<RawSpan> = Vec::new();
    for (_, s) in indexed {
        if seen.insert((s.start, s.end)) {
            distinct.push(s);
        }
    }
    let kept = match policy {
        "allow" => distinct,
        "nested" => {
            let mut kept: Vec<RawSpan> = Vec::new();
            for c in distinct {
                let crossing = kept.iter().any(|e| {
                    let overlaps = c.start < e.end && e.start < c.end;
                    let contains = (c.start <= e.start && e.end <= c.end) || (e.start <= c.start && c.end <= e.end);
                    overlaps && !contains
                });
                if !crossing {
                    kept.push(c);
                }
            }
            kept
        }
        "longest" => {
            let all = distinct.clone();
            distinct.into_iter().filter(|c| {
                !all.iter().any(|o| o.start <= c.start && c.end <= o.end && (o.start < c.start || c.end < o.end))
            }).collect()
        }
        _ => {
            // flat/disallow: weighted interval scheduling (max total score)
            let mut by_end: Vec<usize> = (0..distinct.len()).collect();
            by_end.sort_by_key(|&i| (distinct[i].end, distinct[i].start));
            let ends: Vec<usize> = by_end.iter().map(|&i| distinct[i].end).collect();
            let preds: Vec<usize> = by_end.iter().enumerate().map(|(idx, &i)| {
                let s = distinct[i].start;
                let mut lo = 0usize;
                let mut hi = idx;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if ends[mid] <= s { lo = mid + 1; } else { hi = mid; }
                }
                lo
            }).collect();
            // best[k] = (score, selection of by_end indices) for first k
            let mut best: Vec<(f64, Vec<usize>)> = vec![(0.0, Vec::new())];
            for (idx, &di) in by_end.iter().enumerate() {
                let p = preds[idx];
                let (ps, psel) = &best[p];
                let with_score = ps + distinct[di].conf as f64;
                let mut with_sel = psel.clone();
                with_sel.push(idx);
                let (bs, bsel) = &best[idx];
                let take_with = with_score > *bs
                    || (with_score == *bs && with_sel.len() > bsel.len());
                if take_with {
                    best.push((with_score, with_sel));
                } else {
                    best.push((best[idx].0, best[idx].1.clone()));
                }
            }
            let sel = best.last().map(|x| x.1.clone()).unwrap_or_default();
            let mut out: Vec<RawSpan> = sel.iter().map(|&bi| distinct[by_end[bi]].clone()).collect();
            out.sort_by(|a, b| b.conf.total_cmp(&a.conf).then(a.start.cmp(&b.start)).then(a.end.cmp(&b.end)));
            out
        }
    };
    if policy != "allow" && policy != "flat" && policy != "disallow" {
        // `nested`/`longest`/`allow` keep rank order (already distinct order).
    }
    kept
}

#[allow(clippy::too_many_arguments)]
fn find_spans(logits: &[f32], max_width: usize, threshold: f32, text: &str, starts: &[usize], ends: &[usize], text_len: usize) -> Vec<RawSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    // The rows also hold the words of the choice prefix, which come before the text and have no place in it.
    let prefix = text_len - starts.len();
    for s in 0..starts.len() {
        for wd in 0..max_width {
            let e = s + wd;
            if e >= starts.len() {
                continue;
            }
            let conf = sigmoid(logits[(prefix + s) * max_width + wd]);
            if conf < threshold {
                continue;
            }
            let cs = starts[s];
            let ce = ends[e];
            let span_text: String = chars[cs..ce].iter().collect::<String>().trim().to_owned();
            if span_text.is_empty() {
                continue;
            }
            out.push(RawSpan { text: span_text, conf, start: cs, end: ce });
        }
    }
    out
}

fn span_json(hits: &[SpanHit]) -> Value {
    Value::Array(hits.iter().map(|h| json!({"text": h.text, "confidence": h.confidence, "start": h.start, "end": h.end})).collect())
}

/// Extract one text. Returns the public result and the number of encoded
/// subword tokens over all encoder calls (prompt counted per call, chunk
/// overlaps included; see `usage.prompt_tokens` in docs/server-api.md).
pub fn extract_one_counted(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, opts: &Options) -> Result<(Value, usize), String> {
    extract_one_cancelled(model, text, parsed, opts, None)
}

pub fn extract_one_cancelled(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, opts: &Options, cancelled: Option<&std::sync::atomic::AtomicBool>) -> Result<(Value, usize), String> {
    let tasks = build_tasks(parsed);
    let prefix = classification_prefix(parsed);
    let first = assemble(model, text, parsed, &tasks, &prefix, None)?;
    if first.input_ids.len() <= model.context {
        let n = first.input_ids.len();
        let v = decode_cancelled(model, text, parsed, &tasks, &first, opts, cancelled)?;
        return Ok((v, n));
    }
    extract_long_counted_cancelled(model, text, parsed, opts, &tasks, &prefix, cancelled)
}

pub fn extract_one(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, opts: &Options) -> Result<Value, String> {
    extract_one_counted(model, text, parsed, opts).map(|(v, _)| v)
}

/// One encode+decode of a single (possibly truncated-by-words) text.
/// `max_words` truncates text words before assembly (chunk path sets it).
pub fn extract_chunk(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, opts: &Options, max_words: Option<usize>) -> Result<(Value, Assembled), String> {
    let tasks = build_tasks(parsed);
    let prefix = classification_prefix(parsed);
    let asm = assemble(model, text, parsed, &tasks, &prefix, max_words)?;
    let v = decode(model, text, parsed, &tasks, &asm, opts)?;
    Ok((v, asm))
}

fn decode(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, tasks: &[PromptTask], asm: &Assembled, opts: &Options) -> Result<Value, String> {
    decode_cancelled(model, text, parsed, tasks, asm, opts, None)
}

#[allow(clippy::too_many_arguments)]
fn decode_cancelled(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, tasks: &[PromptTask], asm: &Assembled, opts: &Options, cancelled: Option<&std::sync::atomic::AtomicBool>) -> Result<Value, String> {
    if asm.input_ids.len() > model.context {
        return Err(format!("encoded length {} exceeds model context {}", asm.input_ids.len(), model.context));
    }
    let hidden_states = model.encoder.forward_cancelled(&asm.input_ids, cancelled)?;
    let h = model.hidden;
    let word_embs: Vec<f32> = asm.text_word_first.iter().flat_map(|&p| hidden_states[p * h..(p + 1) * h].iter().copied()).collect();
    let text_len = asm.text_len;

    let mut result = serde_json::Map::new();
    let mut relations_out = serde_json::Map::new();

    // Choice fields map: "parent.field" -> choices
    let mut cls_fields: HashMap<String, Vec<String>> = HashMap::new();
    for st in &parsed.structures {
        for f in &st.fields {
            if let Some(choices) = &f.choices {
                cls_fields.insert(format!("{}.{}", st.name, f.name), choices.clone());
            }
        }
    }

    for (ti, task) in tasks.iter().enumerate() {
        let positions = &asm.special_positions[ti];
        if positions.is_empty() || task.fields.is_empty() {
            match task.kind {
                TaskKind::Entities => { result.insert("entities".into(), json!({})); }
                TaskKind::Relation => { relations_out.insert(task.display_name.clone(), json!([])); }
                TaskKind::Structure => { result.insert(task.schema_name.clone(), json!({})); }
                TaskKind::Classification => {}
            }
            continue;
        }
        let embs: Vec<f32> = positions.iter().flat_map(|&p| hidden_states[p * h..(p + 1) * h].iter().copied()).collect();
        match task.kind {
            TaskKind::Classification => {
                let spec = parsed.classifications.iter().find(|c| c.task == task.schema_name)
                    .ok_or_else(|| format!("missing classification for {}", task.schema_name))?;
                // embs[0] is [P]; embs[1..] are labels.
                let label_embs = &embs[h..];
                // classifier_probs runs classifier.0 -> ReLU -> classifier.2.
                let probs = classifier_probs(model, label_embs, spec)?;
                let outcome = ClassOutcome { labels: spec.labels.clone(), probs, multi_label: spec.multi_label, threshold: spec.cls_threshold, top_k: spec.top_k };
                result.insert(task.schema_name.clone(), class_value(&outcome));
            }
            _ => {
                // count head
                let count = {
                    let p = &embs[..h];
                    let mut x = model.count_pred0.forward(p)?;
                    for v in &mut x { *v = v.max(0.0); }
                    let logits = model.count_pred2.forward(&x)?;
                    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0)
                };
                if count == 0 {
                    match task.kind {
                        TaskKind::Entities => { result.insert("entities".into(), json!({})); }
                        TaskKind::Relation => { relations_out.insert(task.display_name.clone(), json!([])); }
                        _ => { result.insert(task.schema_name.clone(), json!({})); }
                    }
                    continue;
                }
                let field_embs = &embs[h..];
                let n_instances = if matches!(task.kind, TaskKind::Entities) { 1 } else { count };
                let queries_all = model.count_head.forward(field_embs, count)?;
                // entities consume only instance 0.
                let n_fields = task.fields.len();
                let logits_all = model.span_heads.score_queries(&word_embs, &queries_all[..n_instances * n_fields * h], model.max_width)?;
                match task.kind {
                    TaskKind::Entities => {
                        let mut ent_obj = serde_json::Map::new();
                        for (fi, fname) in task.fields.iter().enumerate() {
                            if parsed.attr_labels.contains(fname) {
                                continue;
                            }
                            let spec = parsed.entities.iter().find(|e| &e.name == fname);
                            let dtype_list = spec.map(|s| s.dtype != "str").unwrap_or(true);
                            let thr = spec.and_then(|s| s.threshold).unwrap_or(opts.threshold);
                            let fl_slice = &logits_all[fi * text_len * model.max_width..(fi + 1) * text_len * model.max_width];
                            let raw = find_spans(fl_slice, model.max_width, thr, text, &asm.word_starts, &asm.word_ends, text_len);
                            let kept = finalize(raw, dtype_list, &opts.overlap_policy);
                            let hits: Vec<SpanHit> = kept.into_iter().map(|r| SpanHit { text: r.text, confidence: r.conf, start: r.start, end: r.end }).collect();
                            if dtype_list {
                                // attribute groups attach below (needs raw logits of attr fields)
                                ent_obj.insert(fname.clone(), span_json(&hits));
                            } else if hits.is_empty() {
                                ent_obj.insert(fname.clone(), Value::Null);
                            } else {
                                let hit = &hits[0];
                                ent_obj.insert(fname.clone(), json!({"text": hit.text, "confidence": hit.confidence, "start": hit.start, "end": hit.end}));
                            }
                        }
                        // entity attributes on surviving spans
                        attach_attributes(model, parsed, &mut ent_obj, &logits_all, text_len, &asm.word_starts, &asm.word_ends);
                        result.insert("entities".into(), Value::Object(ent_obj));
                    }
                    TaskKind::Relation => {
                        let thr = parsed.relations.iter().find(|r| r.name == task.schema_name).and_then(|r| r.threshold).unwrap_or(opts.threshold);
                        let mut instances = Vec::new();
                        for inst in 0..count {
                            let mut pair: Vec<Value> = Vec::new();
                            let mut ok = true;
                            for fi in 0..2 {
                                let off = (inst * n_fields + fi) * text_len * model.max_width;
                                let fl = &logits_all[off..off + text_len * model.max_width];
                                let raw = find_spans(fl, model.max_width, thr, text, &asm.word_starts, &asm.word_ends, text_len);
                                let kept = finalize(raw, true, &opts.overlap_policy);
                                if kept.is_empty() {
                                    ok = false;
                                    pair.push(Value::Null);
                                } else {
                                    let r = &kept[0];
                                    pair.push(json!({"text": r.text, "confidence": r.conf, "start": r.start, "end": r.end}));
                                }
                            }
                            if ok && pair.len() == 2 {
                                instances.push(json!({"head": pair[0], "tail": pair[1]}));
                            }
                        }
                        relations_out.insert(task.display_name.clone(), Value::Array(instances));
                    }
                    TaskKind::Structure => {
                        let mut instances = Vec::new();
                        for inst in 0..count {
                            let mut obj = serde_json::Map::new();
                            for (fi, fname) in task.fields.iter().enumerate() {
                                let fspec = parsed.structures.iter().find(|s| s.name == task.schema_name)
                                    .and_then(|s| s.fields.iter().find(|f| &f.name == fname));
                                let dtype_list = fspec.map(|f| f.dtype != "str").unwrap_or(true);
                                let thr = fspec.and_then(|f| f.threshold).unwrap_or(opts.threshold);
                                let key = format!("{}.{}", task.schema_name, fname);
                                if let Some(choices) = cls_fields.get(&key) {
                                    // Choice scores live on the prefix words (before the text);
                                    // choice_field_value scores the prefix tokens directly.
                                    let chosen = choice_field_value(model, choices, dtype_list, thr, &hidden_states, asm, inst, fi, &queries_all, n_fields, opts);
                                    match chosen {
                                        Some(v) => { obj.insert(fname.clone(), v); }
                                        None => { obj.insert(fname.clone(), if dtype_list { json!([]) } else { Value::Null }); }
                                    }
                                } else {
                                    let off = (inst * n_fields + fi) * text_len * model.max_width;
                                    let fl = &logits_all[off..off + text_len * model.max_width];
                                    let raw = find_spans(fl, model.max_width, thr, text, &asm.word_starts, &asm.word_ends, text_len);
                                    let kept = finalize(raw, dtype_list, &opts.overlap_policy);
                                    if dtype_list {
                                        let hits: Vec<SpanHit> = kept.into_iter().map(|r| SpanHit { text: r.text, confidence: r.conf, start: r.start, end: r.end }).collect();
                                        obj.insert(fname.clone(), span_json(&hits));
                                    } else if kept.is_empty() {
                                        obj.insert(fname.clone(), Value::Null);
                                    } else {
                                        let r = &kept[0];
                                        obj.insert(fname.clone(), json!({"text": r.text, "confidence": r.conf, "start": r.start, "end": r.end}));
                                    }
                                }
                            }
                            if obj.values().any(|v| !(v.is_null() || *v == json!([]))) {
                                instances.push(Value::Object(obj));
                            }
                        }
                        result.insert(task.schema_name.clone(), Value::Array(instances));
                    }
                    TaskKind::Classification => unreachable!(),
                }
            }
        }
    }
    if !relations_out.is_empty() {
        result.insert("relation_extraction".into(), Value::Object(relations_out));
    }
    // The package adds every requested relation name (without description)
    // as an empty entry too, even when the display key already holds the
    // instances (format_results: for rel in requested_relations).
    for rel in &parsed.relations {
        if let Some(Value::Object(m)) = result.get_mut("relation_extraction") {
            m.entry(rel.name.clone()).or_insert_with(|| json!([]));
        }
    }
    Ok(Value::Object(result))
}

fn classifier_probs(model: &ExtractionModel, label_embs: &[f32], spec: &ClassSpec) -> Result<Vec<f32>, String> {
    let act = spec.class_act.as_deref().unwrap_or("auto");
    let use_sigmoid = if act == "sigmoid" { true } else if act == "softmax" { false } else { spec.multi_label };
    let mut hg = model.classifier.forward(label_embs)?;
    for v in &mut hg { *v = v.max(0.0); }
    let logits: Vec<f32> = model.classifier2.forward(&hg)?;
    Ok(if use_sigmoid {
        sigmoid_logits(&logits)
    } else {
        softmax(&logits)
    })
}

fn sigmoid_logits(logits: &[f32]) -> Vec<f32> {
    logits.iter().map(|&x| sigmoid(x)).collect()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() { return vec![]; }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

fn class_value(o: &ClassOutcome) -> Value {
    if o.multi_label {
        let mut chosen: Vec<(String, f32)> = o.labels.iter().cloned().zip(o.probs.iter().copied())
            .filter(|(_, p)| *p >= o.threshold).collect();
        if chosen.is_empty() {
            if let Some((i, _)) = o.probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)) {
                chosen.push((o.labels[i].clone(), o.probs[i]));
            }
        }
        if let Some(k) = o.top_k {
            chosen.sort_by(|a, b| b.1.total_cmp(&a.1));
            chosen.truncate(k);
        }
        Value::Array(chosen.iter().map(|(l, p)| json!({"label": l, "confidence": p})).collect())
    } else {
        let best = o.probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).map(|(i, _)| i).unwrap_or(0);
        json!({"label": o.labels.get(best).cloned().unwrap_or_default(), "confidence": o.probs.get(best).copied().unwrap_or(0.0)})
    }
}

#[allow(clippy::too_many_arguments)]
fn choice_field_value(model: &ExtractionModel, choices: &[String], dtype_list: bool, thr: f32, hidden_states: &[f32], asm: &Assembled, inst: usize, fi: usize, queries_all: &[f32], n_fields: usize, _opts: &Options) -> Option<Value> {
    // Prefix word embeddings are the first prefix_len text words.
    let h = model.hidden;
    let prefix_len = asm.prefix_len;
    if prefix_len == 0 {
        return None;
    }
    let prefix_embs: Vec<f32> = asm.text_word_first[..prefix_len].iter().flat_map(|&p| hidden_states[p * h..(p + 1) * h].iter().copied()).collect();
    let query = &queries_all[(inst * n_fields + fi) * h..(inst * n_fields + fi) * h + h];
    let logits = model.span_heads.score_queries(&prefix_embs, query, model.max_width).ok()?;
    let score_of = |choice: &str| -> Option<f32> {
        let cl = choice.to_lowercase();
        let idx = asm.text_tokens[..prefix_len].iter().position(|t| t.to_lowercase() == cl)?;
        Some(sigmoid(logits[idx * model.max_width]))
    };
    if dtype_list {
        let mut sel: Vec<Value> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for c in choices {
            if !seen.insert(c.clone()) { continue; }
            if let Some(s) = score_of(c) {
                if s >= thr {
                    sel.push(json!({"text": c, "confidence": s}));
                }
            }
        }
        Some(Value::Array(sel))
    } else {
        let mut best: Option<(String, f32)> = None;
        for c in choices {
            if let Some(s) = score_of(c) {
                if best.as_ref().is_none_or(|(_, bs)| s > *bs) {
                    best = Some((c.clone(), s));
                }
            }
        }
        match best {
            Some((c, s)) if s >= thr => Some(json!({"text": c, "confidence": s})),
            _ => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_attributes(model: &ExtractionModel, parsed: &ParsedSchema, ent_obj: &mut serde_json::Map<String, Value>, logits_all: &[f32], text_len: usize, starts: &[usize], ends: &[usize]) {
    if parsed.attributes.is_empty() {
        return;
    }
    // For each group, for each content entity present, set the attribute.
    // We need field indices of attribute prompt labels within the entities task fields list.
    let task_fields: Vec<String> = {
        let mut v: Vec<String> = parsed.entity_order.clone();
        let mut extra: Vec<String> = parsed.attr_labels.iter().cloned().collect();
        extra.sort();
        v.extend(extra);
        v
    };
    let mut groups: Vec<(&String, &AttributeGroupSpec)> = parsed.attributes.iter().collect();
    groups.sort_by(|a, b| a.0.cmp(b.0));
    for ename in parsed.entity_order.clone() {
        let hits: Vec<SpanHit> = match ent_obj.get(&ename) {
            Some(Value::Array(a)) => a.iter().filter_map(|v| Some(SpanHit {
                text: v.get("text")?.as_str()?.to_owned(),
                confidence: v.get("confidence")?.as_f64()? as f32,
                start: v.get("start")?.as_u64()? as usize,
                end: v.get("end")?.as_u64()? as usize,
            })).collect(),
            Some(v) if v.is_object() => {
                vec![SpanHit {
                    text: v.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
                    confidence: v.get("confidence").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                    start: v.get("start").and_then(Value::as_u64).unwrap_or(0) as usize,
                    end: v.get("end").and_then(Value::as_u64).unwrap_or(0) as usize,
                }]
            }
            _ => Vec::new(),
        };
        if hits.is_empty() {
            continue;
        }
        let mut new_hits: Vec<Value> = Vec::new();
        for hit in &hits {
            let mut obj = json!({"text": hit.text, "confidence": hit.confidence, "start": hit.start, "end": hit.end}).as_object().unwrap().clone();
            // word start/end of this span
            let ws = starts.iter().position(|&s| s == hit.start);
            let we = ends.iter().position(|&e| e == hit.end);
            if let (Some(ws), Some(we)) = (ws, we) {
                let width = we - ws;
                for (gname, group) in &groups {
                    if let Some(applies) = &group.applies_to {
                        if !applies.iter().any(|a| a == &ename) { continue; }
                    }
                    let indices: Vec<usize> = group.labels.iter()
                        .filter_map(|label| {
                            let prompt = parsed.attr_prompt_labels.get(label)?;
                            task_fields.iter().position(|f| f == prompt)
                        }).collect();
                    if indices.is_empty() { continue; }
                    let logits: Vec<f32> = indices.iter().map(|&fi| logits_all[(fi * text_len + (text_len - starts.len()) + ws) * model.max_width + width]).collect();
                    if group.multi_label {
                        let probs = sigmoid_logits(&logits);
                        let chosen: Vec<Value> = group.labels.iter().zip(probs.iter())
                            .filter(|(_, p)| **p >= group.threshold)
                            .map(|(l, p)| json!({"label": l, "confidence": p})).collect();
                        obj.insert((*gname).clone(), Value::Array(chosen));
                    } else {
                        let probs = softmax(&logits);
                        let best = probs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
                        obj.insert((*gname).clone(), json!({"label": group.labels[best], "confidence": probs[best]}));
                    }
                }
            }
            new_hits.push(Value::Object(obj));
        }
        let is_list = parsed.entities.iter().find(|e| e.name == ename).map(|e| e.dtype != "str").unwrap_or(true);
        ent_obj.insert(ename.clone(), if is_list { Value::Array(new_hits) } else { new_hits.into_iter().next().unwrap_or(Value::Null) });
    }
}

// ---------- long text ----------

#[derive(Clone)]
pub struct ChunkInfo {
    pub start_word: usize,
    pub end_word: usize,
    pub start_char: usize,
    pub end_char: usize,
}

pub fn split_chunks(text: &str, chunk_size: usize, chunk_overlap: usize) -> Vec<(ChunkInfo, String)> {
    let words = split_words(text, false);
    if words.is_empty() {
        return vec![(ChunkInfo { start_word: 0, end_word: 0, start_char: 0, end_char: text.chars().count() }, text.to_owned())];
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let step = chunk_size - chunk_overlap;
    let mut start_word = 0usize;
    loop {
        let end_word = (start_word + chunk_size).min(words.len());
        let sc = words[start_word].start;
        let ec = words[end_word - 1].end;
        let chunk_text: String = chars[sc..ec].iter().collect();
        out.push((ChunkInfo { start_word, end_word, start_char: sc, end_char: ec }, chunk_text));
        if end_word == words.len() {
            break;
        }
        start_word += step;
    }
    out
}

fn shift_value(v: &mut Value, delta: i64) {
    match v {
        Value::Array(a) => { for x in a { shift_value(x, delta); } }
        Value::Object(m) => {
            let is_span = m.contains_key("text") && m.contains_key("start") && m.contains_key("end")
                && m["start"].is_u64() && m["end"].is_u64();
            if is_span {
                let s = m["start"].as_i64().unwrap_or(0) + delta;
                let e = m["end"].as_i64().unwrap_or(0) + delta;
                m.insert("start".into(), json!(s.max(0) as usize));
                m.insert("end".into(), json!(e.max(0) as usize));
            }
            // Recurse into every child, arrays included: entity spans live
            // under arrays (entities -> label -> [spans]), and skipping
            // arrays here left every chunk after the first unshifted, so
            // its spans collapsed onto the first chunk during the merge.
            for (_, x) in m.iter_mut() {
                if !x.is_number() && !x.is_string() && !x.is_boolean() && !x.is_null() {
                    shift_value(x, delta);
                }
            }
        }
        _ => {}
    }
}

fn reslice_and_strip(v: &mut Value, orig_chars: &[char], include_conf: bool, include_spans: bool) {
    match v {
        Value::Array(a) => { for x in a { reslice_and_strip(x, orig_chars, include_conf, include_spans); } }
        Value::Object(m) => {
            let is_span = m.contains_key("text") && m.contains_key("start") && m.contains_key("end") && m["start"].is_u64() && m["end"].is_u64();
            if is_span {
                let s = m["start"].as_u64().unwrap_or(0) as usize;
                let e = m["end"].as_u64().unwrap_or(0) as usize;
                if s <= e && e <= orig_chars.len() {
                    let t: String = orig_chars[s..e].iter().collect::<String>().trim().to_owned();
                    m.insert("text".into(), json!(t));
                }
                if !include_conf {
                    m.remove("confidence");
                }
                if !include_spans {
                    m.remove("start");
                    m.remove("end");
                    if m.len() == 1 && m.contains_key("text") {
                        let t = m.get("text").cloned().unwrap_or(Value::Null);
                        *v = t;
                        return;
                    }
                }
                return;
            }
            let is_class = m.contains_key("label") && m.contains_key("confidence");
            if is_class {
                if include_conf {
                    let label = m.get("label").cloned().unwrap_or(Value::Null);
                    let conf = m.get("confidence").cloned().unwrap_or(Value::Null);
                    *m = serde_json::Map::from_iter([("label".into(), label), ("confidence".into(), conf)]);
                } else {
                    let label = m.get("label").cloned().unwrap_or(Value::Null);
                    *v = label;
                }
                return;
            }
            if m.contains_key("text") && m.contains_key("confidence") && !m.contains_key("start") {
                if include_conf {
                    let t = m.get("text").cloned().unwrap_or(Value::Null);
                    let c = m.get("confidence").cloned().unwrap_or(Value::Null);
                    *m = serde_json::Map::from_iter([("text".into(), t), ("confidence".into(), c)]);
                } else {
                    let t = m.get("text").cloned().unwrap_or(Value::Null);
                    *v = t;
                }
                return;
            }
            for (_, x) in m.iter_mut() {
                reslice_and_strip(x, orig_chars, include_conf, include_spans);
            }
        }
        _ => {}
    }
}

fn is_span_val(v: &Value) -> bool {
    v.as_object().is_some_and(|m| m.contains_key("text") && m.contains_key("start") && m.contains_key("end"))
}

fn canonical(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut parts: Vec<(String, String)> = m.iter().filter(|(k, _)| *k != "confidence").map(|(k, x)| (k.clone(), canonical(x))).collect();
            parts.sort();
            format!("{{{}}}", parts.iter().map(|(k, x)| format!("{k:?}: {x}")).collect::<Vec<_>>().join(", "))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canonical).collect::<Vec<_>>().join(", ")),
        other => format!("{other:?}"),
    }
}

fn rep_conf(v: &Value) -> f64 {
    match v {
        Value::Object(m) => {
            if let Some(c) = m.get("confidence").and_then(Value::as_f64) {
                return c;
            }
            m.values().map(rep_conf).fold(0.0f64, f64::max)
        }
        Value::Array(a) => a.iter().map(rep_conf).fold(0.0f64, f64::max),
        _ => 0.0,
    }
}

fn dedupe_items(items: Vec<Value>, policy: Option<&str>) -> Vec<Value> {
    let mut spans: Vec<Value> = Vec::new();
    let mut others: Vec<Value> = Vec::new();
    for it in items {
        if is_span_val(&it) { spans.push(it); } else { others.push(it); }
    }
    let mut out: Vec<Value> = Vec::new();
    if !spans.is_empty() {
        // reuse resolve_overlaps on RawSpan clones
        let raw: Vec<RawSpan> = spans.iter().map(|v| RawSpan {
            text: v.get("text").and_then(Value::as_str).unwrap_or("").to_owned(),
            conf: v.get("confidence").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            start: v.get("start").and_then(Value::as_u64).unwrap_or(0) as usize,
            end: v.get("end").and_then(Value::as_u64).unwrap_or(0) as usize,
        }).collect();
        let kept = resolve_overlaps(raw, policy.unwrap_or("allow"));
        let mut keyed: Vec<(usize, usize, String, Value)> = kept.iter().map(|r| {
            let v = spans.iter().find(|s| s.get("start").and_then(Value::as_u64) == Some(r.start as u64)
                && s.get("end").and_then(Value::as_u64) == Some(r.end as u64)
                && (s.get("confidence").and_then(Value::as_f64).unwrap_or(0.0) as f32) == r.conf).cloned().unwrap_or(Value::Null);
            (r.start, r.end, r.text.clone(), v)
        }).collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.extend(keyed.into_iter().map(|x| x.3));
    }
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut deduped: Vec<Value> = Vec::new();
    for it in others {
        let k = canonical(&it);
        match seen.get(&k) {
            Some(&idx) => {
                if rep_conf(&it) > rep_conf(&deduped[idx]) {
                    deduped[idx] = it;
                }
            }
            None => {
                seen.insert(k, deduped.len());
                deduped.push(it);
            }
        }
    }
    out.extend(deduped);
    out
}

fn merge_values(values: Vec<Value>, policy: &str) -> Value {
    let orig_values = values.clone();
    let non_empty: Vec<Value> = values.into_iter().filter(|v| !(v.is_null() || *v == json!({}) || *v == json!([]))).collect();
    if non_empty.is_empty() {
        return orig_values.into_iter().next().unwrap_or(Value::Null);
    }
    if non_empty.iter().all(|v| v.as_object().is_some_and(|m| m.contains_key("label") && m.contains_key("confidence"))) {
        return non_empty.into_iter().max_by(|a, b| {
            let ca = a.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            let cb = b.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            ca.total_cmp(&cb)
        }).unwrap_or(Value::Null);
    }
    if non_empty.iter().all(|v| v.is_string()) {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for v in &non_empty { *counts.entry(v.as_str().unwrap().to_owned()).or_default() += 1; }
        let mut best = non_empty[0].clone();
        let mut best_key = (0usize, i64::MAX);
        for (i, v) in non_empty.iter().enumerate() {
            let c = counts[v.as_str().unwrap()];
            let key = (c, -(i as i64));
            if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
                best = v.clone();
                best_key = key;
            }
        }
        return best;
    }
    if non_empty.iter().all(|v| v.is_array()) {
        // Structure instances (objects) merge the way the package merges
        // them: the instance list is deduplicated on the
        // confidence-insensitive canonical key (see merge_instances),
        // and each survivor's fields are then merged field by field.
        // Merging whole instances by representative confidence instead
        // would mix fields from two chunks into one instance.
        let mut items = Vec::new();
        for v in &non_empty { items.extend(v.as_array().unwrap().iter().cloned()); }
        if items.iter().all(|v| v.is_object()) && !items.is_empty() {
            return Value::Array(merge_instances(items, policy));
        }
        return Value::Array(dedupe_items(items, Some(policy)));
    }
    if non_empty.iter().all(|v| v.is_object()) {
        let mut merged = serde_json::Map::new();
        let mut keys: Vec<String> = Vec::new();
        for v in &non_empty {
            for k in v.as_object().unwrap().keys() {
                if !keys.contains(k) { keys.push(k.clone()); }
            }
        }
        for k in keys {
            let vals: Vec<Value> = non_empty.iter().filter_map(|v| v.as_object().unwrap().get(&k).cloned()).collect();
            merged.insert(k, merge_values(vals, policy));
        }
        return Value::Object(merged);
    }
    non_empty.into_iter().next().unwrap_or(Value::Null)
}

/// Merge structure instances across chunks exactly as the package does:
/// duplicate instances (same canonical key ignoring confidences) collapse
/// to one entry whose fields come from `merge_values` over every chunk's
/// copy of that instance (field by field, best confidence per span field,
/// majority for plain strings). Instances keep first-seen order.
fn merge_instances(items: Vec<Value>, policy: &str) -> Vec<Value> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<Value>> = HashMap::new();
    for it in items {
        let key = canonical(&it);
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(it);
    }
    let mut out = Vec::new();
    for key in order {
        let copies = groups.remove(&key).unwrap();
        if copies.len() == 1 {
            out.push(copies.into_iter().next().unwrap());
            continue;
        }
        let mut merged = serde_json::Map::new();
        let mut fields: Vec<String> = Vec::new();
        for c in &copies {
            for f in c.as_object().unwrap().keys() {
                if !fields.contains(f) { fields.push(f.clone()); }
            }
        }
        for f in fields {
            let vals: Vec<Value> = copies.iter().filter_map(|c| c.as_object().unwrap().get(&f).cloned()).collect();
            merged.insert(f, merge_values(vals, policy));
        }
        out.push(Value::Object(merged));
    }
    out
}

pub fn merge_chunk_results(orig: &str, chunks: &[(ChunkInfo, String)], results: Vec<Value>, include_conf: bool, include_spans: bool, scalar_labels: &std::collections::HashSet<String>, policy: &str) -> Value {
    let orig_chars: Vec<char> = orig.chars().collect();
    let mut remapped: Vec<Value> = Vec::new();
    for ((info, _), mut r) in chunks.iter().zip(results) {
        shift_value(&mut r, info.start_char as i64);
        remapped.push(r);
    }
    // merge by keys
    let mut keys: Vec<String> = Vec::new();
    for r in &remapped {
        if let Some(m) = r.as_object() {
            for k in m.keys() {
                if !keys.contains(k) { keys.push(k.clone()); }
            }
        }
    }
    let mut merged = serde_json::Map::new();
    for key in &keys {
        let values: Vec<Value> = remapped.iter().filter_map(|r| r.as_object().unwrap().get(key).cloned()).collect();
        if key == "entities" {
            let mut labels: Vec<String> = Vec::new();
            for v in &values {
                if let Some(m) = v.as_object() {
                    for l in m.keys() {
                        if !labels.contains(l) { labels.push(l.clone()); }
                    }
                }
            }
            let mut em = serde_json::Map::new();
            for label in &labels {
                let mut items: Vec<Value> = Vec::new();
                for v in &values {
                    if let Some(m) = v.as_object() {
                        if let Some(x) = m.get(label) {
                            match x {
                                Value::Array(a) => items.extend(a.iter().cloned()),
                                Value::Null => {}
                                other => items.push(other.clone()),
                            }
                        }
                    }
                }
                let deduped = dedupe_items(items, Some(policy));
                if scalar_labels.contains(label) {
                    em.insert(label.clone(), deduped.into_iter().next().unwrap_or(Value::Null));
                } else {
                    em.insert(label.clone(), Value::Array(deduped));
                }
            }
            merged.insert(key.clone(), Value::Object(em));
        } else if key == "relation_extraction" {
            let mut labels: Vec<String> = Vec::new();
            for v in &values {
                if let Some(m) = v.as_object() {
                    for l in m.keys() {
                        if !labels.contains(l) { labels.push(l.clone()); }
                    }
                }
            }
            let mut rm = serde_json::Map::new();
            for label in &labels {
                let mut items: Vec<Value> = Vec::new();
                for v in &values {
                    if let Some(m) = v.as_object() {
                        if let Some(Value::Array(a)) = m.get(label) {
                            items.extend(a.iter().cloned());
                        }
                    }
                }
                rm.insert(label.clone(), Value::Array(dedupe_items(items, None)));
            }
            merged.insert(key.clone(), Value::Object(rm));
        } else {
            merged.insert(key.clone(), merge_values(values, policy));
        }
    }
    let mut out = Value::Object(merged);
    reslice_and_strip(&mut out, &orig_chars, include_conf, include_spans);
    out
}

/// Long-text extraction with measured subword cost per encoder call.
/// Word windows follow the package (384 words, 64 shared). A window whose
/// encoded length still exceeds the model context (dense scripts, long
/// identifiers) is subdivided at word boundaries and retried; a single
/// word that still does not fit is an error naming the context limit.
#[allow(clippy::too_many_arguments)]
fn extract_long_counted_cancelled(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, opts: &Options, tasks: &[PromptTask], prefix: &[String], cancelled: Option<&std::sync::atomic::AtomicBool>) -> Result<(Value, usize), String> {
    let chunks = split_chunks(text, opts.chunk_size, opts.chunk_overlap);
    let mut results: Vec<Value> = Vec::new();
    let mut infos: Vec<ChunkInfo> = Vec::new();
    let mut prompt_tokens = 0usize;
    for (info, chunk_text) in &chunks {
        if cancelled.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err("extraction cancelled".into());
        }
        let mut parts: Vec<(Value, usize, usize, usize, usize)> = Vec::new();
        extract_window_rec_cancelled(model, chunk_text, parsed, opts, tasks, prefix, info.start_char, &mut parts, cancelled)?;
        for (value, sub_start_char, sub_word_start, sub_word_end, used) in parts {
            prompt_tokens += used;
            infos.push(ChunkInfo { start_word: sub_word_start, end_word: sub_word_end, start_char: sub_start_char, end_char: sub_start_char });
            results.push(value);
        }
    }
    let scalar: std::collections::HashSet<String> = parsed.entities.iter()
        .filter(|e| e.dtype != "list").map(|e| e.name.clone()).collect();
    let policy = opts.overlap_policy.clone().unwrap_or_else(|| "disallow".to_owned());
    let merged = merge_chunk_results(text, &infos.iter().cloned().map(|i| (i, String::new())).collect::<Vec<_>>(), results, true, true, &scalar, &policy);
    Ok((merged, prompt_tokens))
}

/// Extract one window; if its encoding exceeds the context, split it at a
/// word boundary (half the words, no overlap) and recurse. Each part gets
/// its document char offset (window offset + part offset inside window).
#[allow(clippy::too_many_arguments)]
fn extract_window_rec_cancelled(
    model: &ExtractionModel,
    window_text: &str,
    parsed: &ParsedSchema,
    opts: &Options,
    tasks: &[PromptTask],
    prefix: &[String],
    window_start_char: usize,
    out: &mut Vec<(Value, usize, usize, usize, usize)>,
    cancelled: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(), String> {
    let asm = assemble(model, window_text, parsed, tasks, prefix, Some(opts.chunk_size))?;
    if asm.input_ids.len() <= model.context {
        let n = asm.input_ids.len();
        let word_count = asm.word_starts.len();
        let v = decode_cancelled(model, window_text, parsed, tasks, &asm, opts, cancelled)?;
        out.push((v, window_start_char, 0, word_count, n));
        return Ok(());
    }
    let words = split_words(window_text, false);
    if words.len() <= 1 {
        return Err(format!(
            "encoded length {} exceeds model context {}: a single word with the schema prompt already exceeds the context",
            asm.input_ids.len(), model.context
        ));
    }
    let chars: Vec<char> = window_text.chars().collect();
    let half = words.len() / 2;
    let mid_char = words[half].start;
    let left: String = chars[..words[half - 1].end].iter().collect();
    let right: String = chars[mid_char..].iter().collect();
    extract_window_rec_cancelled(model, &left, parsed, opts, tasks, prefix, window_start_char, out, cancelled)?;
    extract_window_rec_cancelled(model, &right, parsed, opts, tasks, prefix, window_start_char + mid_char, out, cancelled)
}

pub fn word_count(text: &str) -> usize {
    split_words(text, true).len()
}

pub fn classification_probs(model: &ExtractionModel, asm: &Assembled, tasks: &[PromptTask]) -> Result<Vec<Vec<f32>>, String> {
    classification_probs_cancelled(model, asm, tasks, None)
}

pub fn classification_probs_cancelled(model: &ExtractionModel, asm: &Assembled, tasks: &[PromptTask], cancelled: Option<&std::sync::atomic::AtomicBool>) -> Result<Vec<Vec<f32>>, String> {
    if asm.input_ids.len() > model.context {
        return Err(format!("encoded length {} exceeds model context {}", asm.input_ids.len(), model.context));
    }
    let hidden_states = model.encoder.forward_cancelled(&asm.input_ids, cancelled)?;
    let h = model.hidden;
    let mut out = Vec::new();
    for (ti, task) in tasks.iter().enumerate() {
        if !matches!(task.kind, TaskKind::Classification) {
            continue;
        }
        let positions = &asm.special_positions[ti];
        if positions.len() < 2 {
            return Err(format!("classification task {} has no label positions", task.schema_name));
        }
        let label_embs: Vec<f32> = positions[1..].iter().flat_map(|&pos| hidden_states[pos * h..(pos + 1) * h].iter().copied()).collect();
        let spec_probs = class_probs_for(model, &label_embs)?;
        out.push(spec_probs);
    }
    Ok(out)
}

pub fn class_probs_for(model: &ExtractionModel, label_embs: &[f32]) -> Result<Vec<f32>, String> {
    let mut hg = model.classifier.forward(label_embs)?;
    for v in &mut hg { *v = v.max(0.0); }
    let logits = model.classifier2.forward(&hg)?;
    // Single-label softmax is the default for systemone questions; the caller
    // (class_value paths) uses multi_label from the spec. Here always softmax,
    // matching how GLiNER2.5-Decide is used for choice/score/noul.
    Ok(softmax(&logits))
}
