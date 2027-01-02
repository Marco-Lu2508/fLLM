// The source scan: every visible string must go through the catalogue lookup (tr()/trPlural in the
// Studio, crate::i18n::tr in the native app), apart from the named exceptions below.
// Rule: a literal of two or more English words that is no argument of tr()/trPlural() (or of a
// display helper proven below) is interface text and is red, wherever it stands: a variable, a
// ternary, an object field, a glued string, a template. An exception names the file and the exact
// object or function whose literals are not interface text, never the shape of the code around a
// literal. A table whose texts are looked up later is named together with the line that does the
// lookup, and this scan checks that the lookup line exists. A helper that looks its argument up
// is proven from its own body (it passes one parameter to tr()); askDialog, toast, say and
// confirmDialog do not, so their arguments are red unless they carry tr() in the expression.
// The lookup excuse is checked, not assumed: the named lookup line must stand in the named
// file (in the function that really gets the value), and every literal of two or more words
// in excused lookup code must BE a catalogue key - a lookup of a glued text ("Searched: x")
// never matches and the text stays English silently. Glued templates and glued strings in
// that code ("${a}: ${b}", 'text' + value, "${x} (current)") are red always, with one word
// too. The labels and details of a tool card are its saved text: a literal handed to a
// card's label/detail field (or to the labelText/detailText computed for it) in a named card
// function must be a key as well, so key and values stay apart until the card is drawn.
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js   (see also desktop/native/tests/i18n.rs)
'use strict';
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..', '..', '..', '..', '..');
const webui = path.join(root, 'rust/engine/src/webui');
const nativeSrc = path.join(root, 'desktop/native/src');

// Reviewed allow list: literals that are not interface text. Each entry is a substring that may appear.
const ALLOW = [
  'fLLM', 'API', 'JSON', 'GGUF', 'KV', 'FPS', 'LoRA', 'MD', 'admin', 'backend', 'device', 'mode', 'CFG',
  'auto', 'none', 'left', 'right', 'off', 'on', 'true', 'false', 'null', 'undefined',
  // JSON field names read from a tool call's arguments (app.rs schedule tool): data, not labels
  'name', 'prompt', 'when', 'deliver',
];

function listDir(dir, ext) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...listDir(p, ext));
    else if (e.name.endsWith(ext)) out.push(p);
  }
  return out;
}

// Named exceptions, by file and exact object or function. Every entry names the object or function
// whose literals are not interface text, or the display line that looks such literals up. Nothing
// is excused by the shape of the code around a literal (a field name, a sink, a file, a pattern
// before it), and the same excuse never stands twice.
const MODEL_TEXT = [
  // [file, object or function name, why it is not interface text]
  ['prompts.js', 'SP_FAMILY_NOTES', 'family notes of the default system prompt, read by the model'],
  ['prompts.js', 'SP_TOOL_TEXT', 'tool descriptions of the default system prompt, read by the model'],
  ['prompts.js', 'spBuild', 'builds the default system prompt for the model'],
  ['prompts.js', 'spTitleMessages', 'builds the title prompt for the model'],
  ['tools.js', 'CT_EXAMPLE', 'example tool arguments quoted in the tool descriptions for the model'],
  ['tools.js', 'CT_TEXT', 'tool descriptions for the model'],
  ['tools.js', 'ctDefs', 'builds the tool definitions (descriptions, property texts) for the model'],
  ['tools.js', 'ctParseArgs', 'the tool arguments parser, never shown'],
  ['tools.js', 'ctTextCalls', 'the tool calls written as text by the model, never shown'],
  ['tools.js', 'ctBudget', 'the tool budget, never shown'],
  ['tools.js', 'ctChatSearch', 'the chat search snippets for the model (the user sees the card label, looked up in ctCardsHtml)'],
  ['tools.js', 'ctRunTool', 'returns the tool result text for the model (the card label and detail are looked up at the display site in ctCardsHtml)'],
  ['tools.js', 'ctGenerate', 'the tool loop driver: its tool result texts go to the model (the confirmation dialog it opens is built with tr() at its call, and a sink literal there stays red)'],
  ['tools.js', 'ctLoop', 'the tool loop instructions for the model'],
  ['tools.js', 'ctClip', 'cuts a tool result for the model, its cut note included'],
  ['tools.js', 'ctHttpError', 'the web error text goes to the model as the tool result (Error: ...); the card detail is the same text'],
  ['skills.js', 'SK_TOOL', 'the skill tool definition for the model'],
  ['skills.js', 'SC_TOOL', 'the schedule tool definition for the model'],
  ['skills.js', 'skCheckToolArgs', 'an argument error for the model (returned as Error: ... to the model)'],
  ['skills.js', 'scCheckToolArgs', 'an argument error for the model'],
  ['skills.js', 'skIndexText', 'the skills part of the system prompt for the model'],
  ['skills.js', 'skTranscript', 'the session transcript for the model that writes a skill'],
  ['skills.js', 'skProposalPrompt', 'the prompt for the model that writes a skill'],
  ['research.js', 'RESEARCH_PLAN_SYSTEM', 'a system prompt for the model'],
  ['research.js', 'RESEARCH_REFLECT_SYSTEM', 'a system prompt for the model'],
  ['research.js', 'researchNoteSystem', 'a system prompt for the model'],
  ['research.js', 'researchReportSystem', 'a system prompt for the model'],
  ['research.js', 'RESEARCH_PLAN_SCHEMA', 'the JSON schema handed to the model'],
  ['research.js', 'RESEARCH_REFLECT_SCHEMA', 'the JSON schema handed to the model'],
  ['projects.js', 'asstStarters', 'the starter suggestions for the model (looked up at the pill: tr(s) in prjRenderStarters)'],
  ['projects.js', 'asstSanitize', 'the assistant sanitizer, never shown'],
  ['projects.js', 'memToolApply', 'the memory tool answers for the model'],
  ['projects.js', 'composeSystem', 'builds the system prompt parts for the model'],
  ['markdown.js', 'TEX_FN', 'the math function names of the TeX renderer, never shown'],
  ['markdown.js', 'highlight', 'the highlighter patterns, never shown'],
  ['artifacts.js', 'previewDocument', 'the preview document head (CSP and styles) around the user code, never shown as text'],
  ['artifacts.js', 'PREVIEW_CSP', 'the content security policy of the preview document, never shown'],
  ['skills.js', 'skCompose', 'the SKILL.md front matter the user edits (its template values are looked up at the skTemplate line)'],
  ['skills.js', 'fllmSkillToolRun', 'the skill tool answers for the model'],
  ['skills.js', 'fllmScheduleToolRun', 'the schedule tool answers for the model (the confirmation summary and its title are built with tr() in the function)'],
  ['research.js', 'researchChat', 'a model request for the research prompts (its error text goes to the research log through tr() at the catch lines of researchRun)'],
  ['research.js', 'researchRun', 'the research loop: its model prompts and fallback sayings go to the model or through tr() at the catch and notice lines'],
  ['research.js', 'researchStream', 'a model request for the research report (its error ends in node.error, shown as it stands)'],
  ['research.js', 'researchRound', 'the note taking for the model (its errors are collected for the research log through tr() at the catch lines)'],
  ['research.js', 'researchPool', 'the note taking for the model (its errors are collected for the research log through tr() at the catch lines)'],
  ['research.js', 'researchSearch', 'a web search for the model notes (its error ends in the research log through tr() at the catch lines, and in the fallback notice through tr())'],
  ['research.js', 'researchFetch', 'a web fetch for the model notes (its error ends in the research log through tr() at the catch lines)'],
  ['dialogs.js', 'FOCUSABLE', 'the focusable selector list of the dialogs, never shown'],
  ['mcp.js', 'mcpRegistry', 'the registry form markup around the looked up texts (its titles and placeholders carry tr() in the expression)'],
  ['research.js', 'findDate', 'a date pattern that reads page text and returns a date, never shown as text'],
  ['chat.js', 'threadMarkdown', 'the exported chat file the user downloads (document data, headings included)'],
  ['chat.js', 'BUILTIN_PRESETS', "the presets' system texts are read by the model (their names are looked up: tr(a.name) in asstRender, projects.js)"],
  ['chat.js', 'continuationMessages', 'the continuation instruction for the model'],
  ['chat.js', 'userContent', 'the file and image instructions for the model'],
  ['rag.js', 'ragPrefix', 'the prompt part for the model (passages and web results with their labels)'],
  ['artifacts.js', 'STYLES', 'the style prompt of each entry is read by the model (its label is looked up: tr(s.label) in the style menu, artifacts.js)'],
  ['projects.js', 'asstParseImport', 'its errors are shown by the caller through tr() (toast(tr(r.error)) in asstImportText)'],
  ['projects.js', 'FOCUSABLE', 'the focusable selector list of the dialogs, never shown'],
  ['models.js', 'benchSpeedTest', 'the speed test prompt for the model, never shown'],
  ['boot.js', '__fllmRebuildPanesForLanguage', 'the pane rebuild log line for the developer console, never shown'],
  ['searchengines.js', 'build_searchEngines', 'the engine test query the user sends as it stands (document data in the request body)'],
  ['rag.js', 'build_searchSettings', 'the embedding test sentences the user sends as they stand (document data in the request body)'],
  ['panels.js', 'sdkMap', 'a code snippet the user copies into their own program (document data, shown in the pre element preSdkSnippet)'],
  ['panels.js', 'updateRouteTesterSample', 'the route tester example requests the user sends as they stand (document data in the textarea txtRouteReq)'],
  ['panels.js', 'updateCliAndSdkSnippets', 'the command line and config the user copies (document data in genCliPre and genTomlPre)'],
  ['markdown.js', 'KEYWORDS', 'the keyword tables of the code highlighter, never shown'],
  ['markdown.js', 'keywordSet', 'builds the highlighter keyword sets, never shown'],
  ['rag.js', 'RAG_STOP', 'the stopword list of the document search, never shown'],
  ['create.js', 'buildCreateRecipe', 'the default system prompt of a recipe, written into the dataset for the model'],
['palette.js', 'commands', 'the palette search keywords; the titles carry tr() in the expression and the keywords are never shown'],
  ['providers.js', 'providerPresetGroups', 'the preset group titles are not drawn (the groups are the two lists provRenderPresets fills); the preset names are looked up with tr() there'],
];
// Tables whose texts are looked up at a display site. The scan checks that the lookup line stands
// in the named file; a table without its lookup line is red for every literal of the table.
const LOOKUP_TABLES = [
  // [file, table, lookup line that must exist in that file, what the line does]
  ['boot.js', 'SHORTCUTS', "tr(s.desc)", 'the shortcuts window and the palette look the descriptions up'],
  ['boot.js', 'FIXED_KEYS', "tr(f.desc)", 'the shortcuts window looks the descriptions up'],
  ['monitor.js', 'MONITOR_HINTS', "tr(hint.title", 'monitorHintText looks the hint titles up'],
  ['voice.js', 'STEPS', "tr(STEPS[tour.step])", 'the tour title looks the step names up'],
  ['voice.js', 'LANGUAGES', "tr(n)", 'the voice language select looks the names up'],
  ['projects.js', 'ASST_META', "tr(s)", 'the starter pills look the suggestions up'],
  ['tools.js', 'ctLabel', "tr(c.labelKey,", 'the tool cards keep key and values apart and look them up when drawn'],
  ['npu.js', 'NPU_EXPLANATION', "tr(t)", 'the NPU card looks the explanation paragraphs up'],
  ['npu.js', 'NPU_SUMMARIES', "tr(m.summary)", 'the NPU card looks the summary up'],
  ['npu.js', 'NPU_WARNING', "tr(state.npu?.warning || NPU_WARNING)", 'the load dialog looks the warning up'],
  ['amdnpu.js', 'AMD_NPU_NOTE', "tr(m.note)", 'the AMD NPU card looks the note up'],
];
// Functions whose returned or built texts reach the page only through tr() at the named line.
// The scan checks that the line exists; the literals of the function are then excused by name.
const LOOKUP_FUNCTIONS = [
  // [file, function, lookup line that must exist somewhere in the web scripts]
  ['projects.js', 'prjFitDoc', "tr(fit.key,"],
  ['core.js', 'confirmDialog', "textContent = message"],
  ['monitor.js', 'rowHtml', "esc(tr(label))"],
  ['monitor.js', 'cardHtml', "esc(tr(title))"],
  ['monitor.js', 'monitorChartTitle', "tr(headLabel)"],
  ['monitor.js', 'monitorHints', "tr(hint.title"],
  ['monitor.js', 'monitorReasonWord', "tr('no request has produced its first token yet')"],
  ['monitor.js', 'monitorThrottleWord', "tr('thermal slowdown')"],
  ['monitor.js', 'monitorMachineLabel', "tr('{0} · node {1}/{2}'"],
  ['monitor.js', 'monitorUnavailable', "monitorReasonWord(monitorUnavailable"],
  ['gpucheck.js', 'fallbackNotice', "tr(n.title)"],
  ['chat.js', 'contextMeterModel', "title = tr(m.title)"],
  ['npu.js', 'npuCardModel', "tr(m.summary)"],
  ['npu.js', 'deviceChoices', "tr(c.label)"],
  ['modelpicker.js', 'mtpSummary', "tr(mtpSummary(facts))"],
  ['modelpicker.js', 'factRows', "escapeHtml(tr(k))"],
  ['skills.js', 'skParseProposal', "toast(tr(parsed.error))"],
  ['npu.js', 'fillDeviceChoices', "tr(c.label)"],
  ['npu.js', 'npuProgressModel', "tr(m.progress.text)"],
  ['npu.js', 'deviceBackendLabel', "deviceBackendLabel(d)"],
  ['sampler.js', 'thinkingChipView', "tr(view.label)"],
  ['amdnpu.js', 'amdNpuText', "tr(m.summary)"],
  ['amdnpu.js', 'amdNpuModel', "tr(m.summary)"],
  ['projects.js', 'prjPartsText', "tr(fit.key,"],
  ['projects.js', 'asstRender', "tr(a.name)"],
  ['palette.js', 'render', "labelOf[it.kind] || tr(it.kind)"],
];
// Functions whose returned or built texts are card labels or details: a literal handed to a
// card's label or detail field (or to the labelText/detailText computed for it) in one of these
// functions must be a catalogue key, so the card keeps key and values apart until it is drawn
// (trLabels/trDetails in tools.js; the same split in tools.rs of the desktop app).
const CARD_FUNCTIONS = [
  ['tools.js', 'ctLabel'],
  ['tools.js', 'ctRunTool'],
  ['tools.js', 'ctGenerate'],
];

// Call helpers whose tr()'d parameter is not looked up inside their own body but at a named
// display line: [file, helper, argument index, line that must exist]. The scan checks the line.
const MANUAL_HELPERS = [
  ['research.js', 'researchPhase', 1, "tr(r.phase)"],
];
// Browser APIs whose string argument is a selector, a media query or an attribute name and is
// never shown. setAttribute is not among them for its value: a title, placeholder or aria-label
// value there is a sink and needs tr() in the expression.
const NAMED_APIS = ['matchMedia', 'querySelector', 'querySelectorAll', 'closest', 'matches', 'getAttribute', 'hasAttribute', 'removeAttribute', 'addEventListener', 'removeEventListener'];
// Files that never run inside the page script bundle: the code runner runs in its own worker
// (its final value and console output are the output of the code the user wrote, never interface
// wording) and the audio worklet only forwards samples. Both paths are served outside the bundle.
const NO_BUNDLE = new Set(['runner.js', 'voice-worklet.js']);
// Objects whose values are short labels the catalogue carries and the display site looks up above.
const LOOKUP_OBJECTS = [
  // [file, object name, lookup line that must exist]
  ['sampler.js', 'THINKING_LEVELS', "tr('Thinking: {0}', name)"],
  ['npu.js', 'DEVICE_BACKEND_NAMES', "deviceBackendLabel(d)"],
  ['npu.js', 'NPU_VENDOR_NAMES', "tr(h.badge)"],
];
// Ids whose textContent is document data or program output, never interface wording: a copied
// example, a snippet for another program, server output or the value of a code run.
const DATA_SINK = new Set(['genTomlPre', 'genCliPre', 'preSdkSnippet', 'preRouteRes', 'preProviderTemplate', 'recipeOutputPre', 'tokVisualWall', 'jinjaOutputPre', 'prePrometheusMetrics']);
const isWords = (text) => {
  const t = text.replace(/<[^>]*>?/g, ' ').replace(/\{[^}]*\}/g, ' ');
  const words = t.replace(/[^A-Za-z ]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
  return words.length >= 2;
};
const visibleWords = (text) => {
  let stripped = '';
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '$' && text[i + 1] === '{') {
      let depth = 1; i += 2;
      while (i < text.length && depth > 0) { if (text[i] === '{') depth++; else if (text[i] === '}') depth--; i++; }
      i--; stripped += ' '; continue;
    }
    stripped += text[i];
  }
  const nodes = [];
  let from = 0;
  for (;;) {
    const gt = stripped.indexOf('>', from);
    if (gt < 0) break;
    const lt = stripped.indexOf('<', gt + 1);
    nodes.push(lt < 0 ? stripped.slice(gt + 1) : stripped.slice(gt + 1, lt));
    if (lt < 0) break;
    from = lt;
  }
  if (!stripped.includes('<')) nodes.push(stripped);
  return nodes.some((n) => isWords(n));
};
// The tokens of one file: comments and regex literals fall out, strings and templates keep their
// raw text, and every token knows its line. A '/' starts a regex where a value is expected.
function tokenize(src) {
  const toks = [];
  const nl = [];
  for (let i = 0; i < src.length; i++) if (src[i] === '\n') nl.push(i);
  const lineAt = (at) => { let lo = 0, hi = nl.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (nl[mid] < at) lo = mid + 1; else hi = mid; } return lo + 1; };
  let i = 0;
  let prevChar = '';
  let prevWord = '';
  const skipString = (at) => {
    const q = src[at]; let j = at + 1;
    while (j < src.length && src[j] !== q && src[j] !== '\n') { if (src[j] === '\\') j++; j++; }
    return src[j] === q ? j + 1 : j;
  };
  while (i < src.length) {
    const c = src[i];
    if (c === '/' && src[i + 1] === '/') { while (i < src.length && src[i] !== '\n') i++; continue; }
    if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); i = e < 0 ? src.length : e + 2; continue; }
    if (c === ' ' || c === '\t' || c === '\r' || c === '\n') { i++; continue; }
    if (c === "'") {
      // a char literal in Rust-like text or a quoted fragment in a comment the tokenizer cannot
      // see: skip one quoted run so its inside (selectors, attribute names) never becomes a token
      const at2 = i;
      i++;
      while (i < src.length && src[i] !== "'" && src[i] !== '\n') { if (src[i] === '\\') i++; i++; }
      if (src[i] === "'") i++;
      if (i - at2 < 3) { prevChar = "'"; prevWord = ''; continue; }
      // longer than a char: fall through as a string by reprocessing from the quote
      i = at2;
    }
    if (c === '/' && !/[\w$\)\]]/.test(prevChar) && prevWord !== 'this') {
      let j = i + 1; let inClass = false;
      while (j < src.length && src[j] !== '\n') {
        if (src[j] === '\\') { j += 2; continue; }
        if (src[j] === '[') inClass = true;
        else if (src[j] === ']') inClass = false;
        else if (src[j] === '/' && !inClass) { j++; break; }
        j++;
      }
      while (j < src.length && /[a-z]/i.test(src[j])) j++;
      i = j; prevChar = ')'; prevWord = ''; continue;
    }
    if (c === '`') {
      const start = i; let j = i + 1; let raw = ''; const pieces = []; let cur = ''; const holes = [];
      while (j < src.length) {
        if (src[j] === '\\') { const e = src[j] + (src[j + 1] || ''); raw += e; cur += e; j += 2; continue; }
        if (src[j] === '`') { j++; break; }
        if (src[j] === '$' && src[j + 1] === '{') {
          pieces.push(cur); cur = '';
          const holeAt = j + 2;
          let depth = 1; j += 2;
          while (j < src.length && depth > 0) {
            const h = src[j];
            if (h === '"' || h === "'") { j = skipString(j); continue; }
            if (h === '`') { j++; while (j < src.length) { if (src[j] === '\\') j++; else if (src[j] === '`') { j++; break; } j++; } continue; }
            if (h === '{') depth++;
            else if (h === '}') depth--;
            j++;
          }
          holes.push([holeAt, j - 1]);
          raw += ' '; continue;
        }
        raw += src[j]; cur += src[j]; j++;
      }
      pieces.push(cur);
      toks.push({ kind: 'tpl', raw, pieces, at: start, line: lineAt(start) });
      // Strings and templates inside ${...} are tokens of their own: a bare literal there
      // (a title attribute, an error fallback) is interface text exactly like one outside.
      for (const [h0, h1] of holes) {
        const inner = src.slice(h0, h1);
        for (const t2 of tokenize(inner)) {
          toks.push({ ...t2, at: t2.at + h0, line: lineAt(t2.at + h0) });
        }
      }
      i = j; prevChar = '`'; prevWord = ''; continue;
    }
    if (c === '"' || c === "'") {
      const q = c; const start = i; let j = i + 1; let raw = ''; let closed = false;
      while (j < src.length) {
        if (src[j] === '\\') { raw += src[j] + (src[j + 1] || ''); j += 2; continue; }
        if (src[j] === q) { closed = true; break; }
        if (src[j] === '\n') break;
        raw += src[j]; j++;
      }
      if (closed) toks.push({ kind: 'str', raw, at: start, line: lineAt(start) });
      i = closed ? j + 1 : start + 1; prevChar = q; prevWord = ''; continue;
    }
    if (/[A-Za-z_$]/.test(c)) {
      let j = i;
      while (j < src.length && /[\w$]/.test(src[j])) j++;
      prevWord = src.slice(i, j); prevChar = src[j - 1]; i = j; continue;
    }
    prevChar = c; if (!/[\w$]/.test(c)) prevWord = '';
    i++;
  }
  return toks;
}
const decode = (raw) => {
  try { return JSON.parse('"' + raw.replace(/"/g, '\\"') + '"'); } catch { return raw.replace(/\\'/g, "'").replace(/\\"/g, '"').replace(/\\\\/g, '\\'); }
};
// The function and table heads of one file, in order. The enclosing name of a token is the last
// head before it: enough to match the named objects above (a nested function is its own head).
function headsOf(src) {
  const heads = [];
  const re = /(?:^|\n)\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)|(?:^|\n)\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>|(?:^|\n)\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?[A-Za-z_$][\w$]*\s*=>|(?:^|\n)\s*(?:window\.)?([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>|(?:^|\n)\s*(?:window\.)?([A-Za-z_$][\w$]*)\s*=\s*async\s*\(([^)]*)\)|(?:^|\n)\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*[\[{]\/|(?:^|\n)\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=/g;
  for (const m of src.matchAll(re)) {
    heads.push({ name: m[1] || m[3] || m[5] || m[6] || m[8] || m[10] || m[11], params: (m[2] || m[4] || m[7] || m[9] || '').split(',').map((x) => x.trim().split(/[\s=]/)[0]).filter((x) => /^[A-Za-z_$][\w$]*$/.test(x)), at: m.index, end: m.index + m[0].length });
  }
  return heads;
}
function enclosingOf(heads, at) {
  let lo = 0, hi = heads.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (heads[mid].at < at) lo = mid + 1; else hi = mid; }
  return lo > 0 ? heads[lo - 1] : null;
}
// Every head whose body holds a token, nearest first. A function body ends at its matching
// brace; a const table ([ or {) runs to the next head. A head from earlier in the file therefore
// never excuses a literal in a later function (BUILTIN_PRESETS must not excuse chatAction).
// Index just past a template literal at src[at] === '`', holes and nested templates included.
function skipTpl(src, at) {
  let j = at + 1;
  while (j < src.length) {
    const c = src[j];
    if (c === '\\') { j += 2; continue; }
    if (c === '`') return j + 1;
    if (c === '$' && src[j + 1] === '{') {
      let d = 1; j += 2;
      while (j < src.length && d > 0) {
        const h = src[j];
        if (h === '"' || h === "'") { const q = h; j++; while (j < src.length && src[j] !== q && src[j] !== '\n') { if (src[j] === '\\') j++; j++; } j++; continue; }
        if (h === '`') { j = skipTpl(src, j); continue; }
        if (h === '{') d++;
        else if (h === '}') d--;
        j++;
      }
      continue;
    }
    j++;
  }
  return j;
}
function enclosingAll(heads, at, src) {
  const out = [];
  for (let i = heads.length - 1; i >= 0; i--) {
    if (heads[i].at >= at) continue;
    const h = heads[i];
    let end;
    const headText = src.slice(h.at, h.end);
    if (/=\s*[\[{]/.test(headText)) {
      end = i + 1 < heads.length ? heads[i + 1].at : src.length;
    } else {
      let d = 0; let j = src.indexOf('{', h.end); let seen = false; end = src.length;
      while (j >= 0 && j < src.length) {
        const c = src[j];
        if (c === '"' || c === "'") { const q = c; j++; while (j < src.length && src[j] !== q && src[j] !== '\n') { if (src[j] === '\\') j++; j++; } j++; continue; }
        if (c === '`') { j = skipTpl(src, j); continue; }
        if (c === '/' && src[j + 1] === '/') { while (j < src.length && src[j] !== '\n') j++; continue; }
        if (c === '/' && src[j + 1] === '*') { const e = src.indexOf('*/', j + 2); j = e < 0 ? src.length : e + 2; continue; }
        if (c === '{') { d++; seen = true; }
        else if (c === '}') { d--; if (seen && d === 0) { end = j; break; } }
        j++;
      }
    }
    if (at < end) out.push(h.name);
    if (out.length >= 12) break;
  }
  return out;
}
// Depth of a position inside the call that opens at openAt: -1 when the call closed before it.
function callArgAt(src, openAt, at) {
  let depth = 0; let brackets = 0; let braces = 0; let arg = 0;
  let i = openAt;
  while (i < at) {
    const c = src[i];
    if (c === '"' || c === "'") { const q = c; i++; while (i < at && src[i] !== q) { if (src[i] === '\\') i++; i++; } i++; continue; }
    if (c === '`') { i++; while (i < at && src[i] !== '`') { if (src[i] === '\\') i++; i++; } i++; continue; }
    if (c === '/' && src[i + 1] === '/') { while (i < at && src[i] !== '\n') i++; continue; }
    if (c === '(') depth++;
    else if (c === ')') { depth--; if (depth === 0) return -1; }
    else if (c === '[') brackets++;
    else if (c === ']') brackets--;
    else if (c === '{') braces++;
    else if (c === '}') braces--;
    else if (c === ',' && depth === 1 && brackets === 0 && braces === 0) arg++;
    i++;
  }
  return depth === 1 && brackets === 0 && braces === 0 ? arg : -2;
}
function scanWeb() {
  const findings = [];
  const files = listDir(webui, '.js').map((p) => path.relative(webui, p));
  const enKeys = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
  // Span of the named function or table in one file, from the scan's own head list: a function
  // runs to its matching brace, a const table to the next head. The span decides whether a
  // lookup line stands in the function that really gets the value.
  const spanCache = new Map();
  const namedSpan = (file, name) => {
    const cacheKey = `${file}\u0000${name}`;
    if (spanCache.has(cacheKey)) return spanCache.get(cacheKey);
    spanCache.set(cacheKey, null);
    const src = fs.existsSync(path.join(webui, file)) ? fs.readFileSync(path.join(webui, file), 'utf8') : '';
    const heads = headsOf(src);
    const idx = heads.findIndex((h) => h.name === name);
    if (idx < 0) return null;
    const h = heads[idx];
    let end;
    if (/^[ \t]*[\[{]/.test(src.slice(h.end, h.end + 6)) || /=\s*[\[{]/.test(src.slice(h.at, h.end))) {
      end = idx + 1 < heads.length ? heads[idx + 1].at : src.length;
    } else {
      let d = 0; let j = src.indexOf('{', h.end); let seen = false; end = src.length;
      while (j >= 0 && j < src.length) {
        const c = src[j];
        if (c === '"' || c === "'") { const q = c; j++; while (j < src.length && src[j] !== q && src[j] !== '\n') { if (src[j] === '\\') j++; j++; } j++; continue; }
        if (c === '`') { j = skipTpl(src, j); continue; }
        if (c === '/' && src[j + 1] === '/') { while (j < src.length && src[j] !== '\n') j++; continue; }
        if (c === '/' && src[j + 1] === '*') { const e = src.indexOf('*/', j + 2); j = e < 0 ? src.length : e + 2; continue; }
        if (c === '{') { d++; seen = true; }
        else if (c === '}') { d--; if (seen && d === 0) { end = j; break; } }
        j++;
      }
    }
    const span = [h.at, end];
    spanCache.set(cacheKey, span);
    return span;
  };
  // A named lookup line stands in the named function when one of its occurrences lies inside
  // the span. The named function must also be that span's own head (enclosingOf), not only a
  // head that happens to contain the position: that is what a nested, unnamed function would
  // otherwise borrow. Tables and objects run to the next head and have no body of their own.
  const inNamedFunction = (file, name, line) => {
    const src = fs.existsSync(path.join(webui, file)) ? fs.readFileSync(path.join(webui, file), 'utf8') : '';
    const span = namedSpan(file, name);
    if (!span) return false;
    // Forms the named function itself gets: the line in its own body (a nested function that
    // builds the value for it counts only when the head is the named one), or in any function
    // the named one calls by name inside its span (a display helper it returns the value to).
    const heads = headsOf(src);
    const at = src.indexOf(line, span[0]);
    if (at >= 0 && at < span[1]) {
      const enc = enclosingOf(heads, at);
      if (enc && enc.name === name) return true;
    }
    const body = src.slice(span[0], span[1]);
    // Callers and callees: a function that calls the named one (its display site) or is
    // called by it (its display helper) can hold the lookup for its values.
    const related = new Set([name]);
    for (const h of heads) {
      if (h.name === name) continue;
      const hspan = namedSpan(file, h.name);
      if (!hspan) continue;
      const hbody = src.slice(hspan[0], hspan[1]);
      const callsNamed = new RegExp(`\\b${name.replace(/[$]/g, '\\$&')}\\s*\\(`).test(hbody);
      const calledByNamed = new RegExp(`\\b${h.name.replace(/[$]/g, '\\$&')}\\s*\\(`).test(body);
      if (callsNamed || calledByNamed) related.add(h.name);
    }
    for (const callee of related) {
      const cspan = namedSpan(file, callee);
      if (!cspan) continue;
      let at2 = src.indexOf(line, cspan[0]);
      while (at2 >= 0 && at2 < cspan[1]) {
        const enc2 = enclosingOf(heads, at2);
        if (enc2 && enc2.name === callee) return true;
        at2 = src.indexOf(line, at2 + 1);
      }
    }
    // Tables and objects have no body of their own: the line standing in their file is the
    // display site the entry names (the named head is a const table head).
    const namedHead = heads.find((h) => h.name === name);
    if (namedHead && /^[ \t]*[\[{]/.test(src.slice(namedHead.end, namedHead.end + 6))) {
      return src.includes(line);
    }
    if (namedHead && /(?:^|\n)\s*(?:const|let|var)\s+/.test(src.slice(namedHead.at, namedHead.end + 2)) && /^[ \t]*['"`]/.test(src.slice(namedHead.end, namedHead.end + 6))) {
      return src.includes(line);
    }
    return false;
  };
  const modelByFile = new Map();
  for (const [f, name] of MODEL_TEXT) {
    if (!modelByFile.has(f)) modelByFile.set(f, new Set());
    if (modelByFile.get(f).has(name)) findings.push(`${f}: model text ${name} stands twice`);
    modelByFile.get(f).add(name);
  }
  const lookupFnByFile = new Map();
  for (const [f, name, line] of LOOKUP_FUNCTIONS) {
    if (!lookupFnByFile.has(f)) lookupFnByFile.set(f, new Map());
    lookupFnByFile.get(f).set(name, line);
  }
  const lookupTableByFile = new Map();
  for (const [f, name, line] of LOOKUP_TABLES) {
    if (!lookupTableByFile.has(f)) lookupTableByFile.set(f, new Map());
    lookupTableByFile.get(f).set(name, line);
  }
  const sources = new Map(files.map((rel) => [rel, fs.readFileSync(path.join(webui, rel), 'utf8')]));
  const everySrc = [...sources.values()].join('\n');
  const lookupOk = new Map();
  const seenNamed = new Set();
  const namedKey = (file, name) => `${file}\u0000${name}`;
  const checkLookup = (file, name, line) => {
    const k = namedKey(file, name);
    if (seenNamed.has(k)) {
      findings.push(`${file}: named lookup ${name} stands twice`);
      return;
    }
    seenNamed.add(k);
    // The lookup line must stand in the named file (a line that stands only somewhere else
    // in the joined sources proves nothing about the values this function hands over), and
    // for a function entry the lookup must happen in the value's own function or in a named
    // callee of it - the function that really gets the value, not somewhere in the file.
    const inFile = (sources.get(file) || '').includes(line);
    lookupOk.set(k, inFile && inNamedFunction(file, name, line));
    if (!inFile) findings.push(`${file}: named lookup for ${name} not found in ${file}: ${line}`);
    else if (!lookupOk.get(k)) findings.push(`${file}: named lookup for ${name} not in a form ${name} gets: ${line}`);
  };
  for (const [f, name, line] of LOOKUP_TABLES) checkLookup(f, name, line);
  for (const [f, name, line] of LOOKUP_FUNCTIONS) checkLookup(f, name, line);
  for (const [f, name, , line] of MANUAL_HELPERS) checkLookup(f, name, line);
  for (const [f, name, line] of LOOKUP_OBJECTS) checkLookup(f, name, line);
  const cardFnByFile = new Map();
  for (const [f, name] of CARD_FUNCTIONS) {
    if (!cardFnByFile.has(f)) cardFnByFile.set(f, new Set());
    cardFnByFile.get(f).add(name);
  }
  const lookupObjectByFile = new Map();
  for (const [f, name] of LOOKUP_OBJECTS) {
    if (!lookupObjectByFile.has(f)) lookupObjectByFile.set(f, new Set());
    lookupObjectByFile.get(f).add(name);
  }
  // CSS class names: from the stylesheets, from class attributes of the shell, and from class
  // contexts in the scripts. A literal made only of those names is a class list, never shown.
  const cssClasses = new Set();
  const addClasses = (text) => { for (const t of String(text).split(/\s+/)) if (/^-?[A-Za-z][\w-]*$/.test(t)) cssClasses.add(t); };
  for (const css of ['style.css', 'chat.css']) {
    const p = path.join(webui, css);
    if (fs.existsSync(p)) for (const m of fs.readFileSync(p, 'utf8').matchAll(/\.(-?[A-Za-z][\w-]*)/g)) cssClasses.add(m[1]);
  }
  const shellSrc = sources.get('shell.html') || '';
  for (const m of shellSrc.matchAll(/class="([^"]*)"/g)) addClasses(m[1]);
  const toksByFile = new Map();
  const headsByFile = new Map();
  for (const rel of files) {
    if (rel.startsWith('tests')) continue;
    toksByFile.set(rel, tokenize(sources.get(rel)));
    headsByFile.set(rel, headsOf(sources.get(rel)));
  }
  for (const [rel, toks] of toksByFile) {
    const src = sources.get(rel);
    for (const tok of toks) {
      const before = src.slice(Math.max(0, tok.at - 60), tok.at);
      if (/class\s*=\s*$/.test(before) || /className\s*=\s*$/.test(before) || /classList\.(?:add|remove|toggle)\(\s*$/.test(before)) {
        addClasses(decode(tok.raw));
      }
      if (tok.kind === 'tpl') for (const m of tok.raw.matchAll(/class="([^"$]*)"/g)) addClasses(m[1]);
      if (tok.kind === 'str') for (const m of tok.raw.matchAll(/class="([^"$]*)"/g)) addClasses(m[1]);
    }
  }
  const isClassList = (text) => {
    const words = text.trim().split(/\s+/).filter(Boolean);
    return words.length >= 2 && words.every((w) => cssClasses.has(w));
  };
  // Display helpers proven from their own bodies: a function that passes one parameter to tr()
  // (or to the markdown L()) looks that argument up, so literals handed to it in that position
  // are excused. askDialog, toast, say, confirmDialog pass no parameter to tr() and stay sinks.
  const helpersByFile = new Map();
  for (const [rel, heads] of headsByFile) {
    const src = sources.get(rel);
    const map = new Map();
    heads.forEach((h, idx) => {
      if (!h.params.length) return;
      const from = h.end;
      // The body of this function only: up to the next head at the same or a shallower level.
      // A tr(param) in a later function proves nothing about this one.
      const to = idx + 1 < heads.length ? heads[idx + 1].at : Math.min(src.length, from + 12000);
      const body = src.slice(from, Math.min(to, from + 12000));
      h.params.forEach((p, pi) => {
        if (new RegExp(`\\b(?:tr|trPlural|L)\\s*\\(\\s*${p}(?=[,)])`).test(body)) {
          if (!map.has(h.name)) map.set(h.name, new Set());
          map.get(h.name).add(pi);
        }
      });
    });
    helpersByFile.set(rel, map);
  }
  for (const [f, name, argIdx] of MANUAL_HELPERS) {
    if (!helpersByFile.has(f)) helpersByFile.set(f, new Map());
    const map = helpersByFile.get(f);
    if (!map.has(name)) map.set(name, new Set());
    map.get(name).add(argIdx);
  }
  const inCallArg = (rel, tok, names) => {
    const src = sources.get(rel);
    for (const name of names) {
      const openAt = src.lastIndexOf(name + '(', tok.at);
      if (openAt < 0) continue;
      if (src[openAt - 1] && /[\w$]/.test(src[openAt - 1])) continue;
      const arg = callArgAt(src, openAt + name.length, tok.at);
      if (arg >= 0) return arg;
    }
    return -1;
  };
  for (const rel of files) {
    if (rel.startsWith('tests')) continue;
    if (rel === 'i18n.js') continue; // the lookup itself
    if (NO_BUNDLE.has(rel)) continue; // served outside the page bundle (worker, audio worklet)
    const src = sources.get(rel);
    const toks = toksByFile.get(rel) || [];
    const heads = headsByFile.get(rel) || [];
    const modelNames = modelByFile.get(rel) || new Set();
    const lookupNames = new Set([...(lookupFnByFile.get(rel)?.keys() || []), ...(lookupTableByFile.get(rel)?.keys() || []), ...(lookupObjectByFile.get(rel) || [])]);
    const helpers = helpersByFile.get(rel) || new Map();
    const sinkAt = (at) => {
      const before = src.slice(Math.max(0, at - 90), at);
      let m = before.match(/\.(textContent|title|placeholder|innerHTML)\s*=\s*[^=\n]*$/);
      if (m) return m[1];
      if (/\.insertAdjacentHTML\s*\([^)]*$/.test(before)) return 'insertAdjacentHTML';
      if (/\.setAttribute\s*\(\s*(['"])(?:title|placeholder|aria-label)\1\s*,\s*$/.test(before)) return 'setAttribute';
      if (/\btoast\s*\(\s*$/.test(before)) return 'toast';
      if (/\bconfirmDialog\s*\(\s*$/.test(before)) return 'confirmDialog';
      if (/\baskDialog\s*\([^)]*$/.test(before)) return 'askDialog';
      if (/\bsay\s*\(\s*$/.test(before)) return 'say';
      return null;
    };
    const skipSinkId = (at) => {
      const before = src.slice(Math.max(0, at - 160), at);
      const m = before.match(/\$[(](['"])([\w-]+)\1[)]\s*\.\s*(?:textContent|innerHTML)\s*=\s*[^=]*$/) || before.match(/getElementById[(](['"])([\w-]+)\1[)]\s*\.\s*(?:textContent|innerHTML)\s*=\s*[^=]*$/);
      return m ? m[2] : null;
    };
    for (const tok of toks) {
      const head = enclosingOf(heads, tok.at);
      const enc = head ? head.name : '';
      const encAll = enclosingAll(heads, tok.at, src);
      const before = src.slice(Math.max(0, tok.at - 30), tok.at);
      if (/\/[/*]\s*$/.test(before) || /\*\s*$/.test(before)) continue; // inside a comment the tokenizer kept
      if (/\b(?:tr|trPlural|L)\s*\(\s*$/.test(before)) continue;
      const text = tok.kind === 'tpl' ? tok.raw : tok.raw;
      const dec = tok.kind === 'str' ? decode(tok.raw) : text;
      const joined = tok.kind === 'tpl' ? tok.pieces.join('') : dec;
      const wordy = tok.kind === 'tpl' ? visibleWords(text) : isWords(text);
      const cardNames = cardFnByFile.get(rel) || new Set();
      const inCardFn = cardNames.has(enc) || encAll.some((n) => cardNames.has(n));
      const gluedTpl = tok.kind === 'tpl' && tok.pieces.length > 1 && tok.pieces.some((pc) => pc.trim().length > 0);
      const gluedAfter = (() => {
        let j = tok.at + 1;
        if (tok.kind === 'tpl') { while (j < src.length && src[j] !== '`') { if (src[j] === '\\') j++; j++; } }
        else { const q = src[tok.at]; let k = tok.at + 1; while (k < src.length && src[k] !== q) { if (src[k] === '\\') k++; k++; } j = k + 1; }
        const next = src.slice(j, j + 24);
        const prev = src.slice(Math.max(0, tok.at - 30), tok.at);
        // an immediate concatenation only: the quote ends the literal, a '+' follows at once,
        // or a '+' stands at once before it. A '+' later in the statement is another literal's.
        return (/^\s*\\+/.test(next) && !/^\s*\\+\\s*(?:[0-9]|'')/.test(next)) || /\\+\\s*$/.test(prev) ;
      })();
      const lineBefore = src.slice(src.lastIndexOf('\n', Math.max(0, tok.at - 1)) + 1, tok.at);
      const cardField = inCardFn && (/\blabel\s*:/.test(lineBefore) || /\bdetail\s*:/.test(lineBefore) || /\blabelText\b/.test(lineBefore) || /\bdetailText\b/.test(lineBefore)) && !/\bkey\s*:/.test(lineBefore) && !/\bvalues\s*:/.test(lineBefore);
      // A literal the scan excuses as looked up later (in a named lookup table, function or
      // object) or as a card label/detail must BE a catalogue key, and a glued template or
      // glued string in such code is red always, with one word too: the finished text can
      // never be a plain key. Class lists stay out by the exact class names of the sheets.
      if (inCardFn && cardField && (tok.kind === 'tpl' || wordy || gluedAfter || /[A-Za-z]/.test(dec) || enKeys.has(dec.trim()))) {
        if (tok.kind === 'tpl' || (enKeys.has(dec.trim()) && !gluedAfter) || gluedTpl || (gluedAfter && /[A-Za-z]/.test(dec))) {
          if (tok.kind === 'tpl') findings.push(`${rel}:${tok.line}: glued card template (key kept apart from its values) "${text.replace(/\s+/g, ' ').trim().slice(0, 70)}"`);
          else if (!enKeys.has(dec.trim())) findings.push(`${rel}:${tok.line}: card text not a catalogue key "${dec.replace(/\s+/g, ' ').trim().slice(0, 70)}"`);
          else if (gluedAfter) findings.push(`${rel}:${tok.line}: glued card text "${dec.replace(/\s+/g, ' ').trim().slice(0, 70)}"`);
          continue;
        }
        if (tok.kind === 'str' && enKeys.has(dec.trim()) && !gluedAfter) continue;
      }
      if (!wordy && !(inCardFn && cardField)) continue;
      if (!wordy && tok.kind === 'tpl' && (lookupNames.has(enc) || encAll.some((n) => lookupNames.has(n))) && gluedTpl) {
        findings.push(`${rel}:${tok.line}: glued template in lookup code "${text.replace(/\s+/g, ' ').trim().slice(0, 70)}"`);
        continue;
      }
      if (!wordy && (lookupNames.has(enc) || encAll.some((n) => lookupNames.has(n))) && gluedAfter && /[A-Za-z]/.test(dec)) {
        findings.push(`${rel}:${tok.line}: glued string in lookup code "${dec.replace(/\s+/g, ' ').trim().slice(0, 70)}"`);
        continue;
      }
      if (tok.kind === 'str' && !visibleWords(text) && (text.includes('<') || /=\s*"/.test(text) || /:\\s*[\d.]/.test(text) || text.trim().startsWith('?'))) continue; // a markup, attribute or style fragment without a text node, or a query string
      if (tok.kind === 'str' && text.trim().startsWith('?')) continue; // a query string glued to a route
      if (tok.kind === 'str' && !/[.!?]/.test(text) && (/=\s*"/.test(text) || (/:/.test(text) && /;/.test(text)))) continue; // a glued tag or style fragment (no sentence of its own)
      if (inCallArg(rel, tok, ['tr', 'trPlural']) >= 0) continue; // an argument of the lookup (a value, or link markup handed to it)
      if (modelNames.has(enc) || encAll.some((n) => modelNames.has(n))) { if (!sinkAt(tok.at)) continue; }
      if (tok.kind === 'str' && text.includes('<')) {
        // a markup fragment: its text nodes count, and a bare title/placeholder/aria-label value
        // inside it is visible even though it stands inside a tag
        const attrM = /\b(?:title|placeholder|aria-label|alt)="([^"$]{2,})"/.exec(text);
        if (attrM && /[A-Za-z]{3,}/.test(attrM[1]) && !ALLOW.some((a) => attrM[1].trim() === a)) {
          findings.push(`${rel}:${tok.line}: bare attribute "${attrM[1].replace(/\s+/g, ' ').trim().slice(0, 60)}"`);
        } else if (visibleWords(text)) {
          findings.push(`${rel}:${tok.line}: bare markup "${text.replace(/\s+/g, ' ').trim().slice(0, 60)}"`);
        }
        continue;
      }
      if (tok.kind === 'str' && /^(?:https?:\/\/|\/)[^\s"']*$/.test(joined.trim()) && !enKeys.has(joined.trim())) continue; // a URL or route, never shown as text
      if (tok.kind === 'str' && /(?:style|width|height|min-width|max-height|display|gap|flex|align|justify|overflow|margin|padding)\s*:/i.test(dec) && !/[A-Za-z]{3,}\s+[A-Za-z]{3,}/.test(dec.replace(/[^A-Za-z ]/g, ' '))) continue; // a CSS fragment, never shown
      if (tok.kind === 'str' && dec.trim() === 'default-src \'none\'; img-src data: blob:; style-src \'unsafe-inline\'; script-src \'unsafe-inline\'') continue; // the preview CSP, never shown
      const sink = sinkAt(tok.at);
      // A named model-text or lookup excuse never covers a visible sink: a bare literal handed
      // to askDialog/toast/say/textContent/title/placeholder inside such a function is shown.
      if (!sink && (modelNames.has(enc) || encAll.some((n) => modelNames.has(n)))) continue;
      if (!sink && (lookupNames.has(enc) || encAll.some((n) => lookupNames.has(n)))) {
        const names = [...new Set([enc, ...encAll].filter((n) => lookupNames.has(n)))];
        const allOk = names.length > 0 && names.every((n) => lookupOk.get(`${rel}\u0000${n}`) !== false);
        if (allOk) {
          if (isClassList(dec) || isClassList(text)) continue;
          if (!/\s/.test(dec.trim()) && /^[A-Za-z0-9_./:\[\]+-]+$/.test(dec.trim())) continue;
          if (ALLOW.some((a) => dec.trim() === a)) continue;
          if (tok.kind === 'str' && enKeys.has(dec.trim())) continue;
          if (tok.kind === 'tpl' && enKeys.has(tok.pieces.map((pc, idx) => (idx ? `{${idx - 1}}` : '') + pc).join(''))) continue;
          const shown = text.replace(/\s+/g, ' ').trim().slice(0, 70);
          findings.push(`${rel}:${tok.line}: looked-up text not a catalogue key "${shown}"`);
          continue;
        }
      }
      if (tok.kind === 'tpl' && !sink) {
        const rawT = tok.raw.trim();
        // a URL template (route in, query out) or a media type: its pieces are identifiers
        if (/^(?:\/|[A-Za-z][\w-]*\/|data:image)/.test(rawT)) continue; // a route template: starts with the route, holes are values
        if (/^(?:data:image|[A-Za-z][\w-]*\/)/.test(rawT)) {
          const plain = rawT.replace(/<[^>]*>?/g, ' ').replace(/\{[^}]*\}/g, ' ');
          const words = plain.replace(/[^A-Za-z ]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
          const onlyIds = words.every((w) => /^(?:[a-z][a-z0-9-]*)$/i.test(w) && !/[.!?]/.test(rawT));
          if (onlyIds && words.length >= 2) continue; // a URL, a media type or a chart id, never shown as text
        }
        // a CSS fragment (a style value in a glued string): declarations only, no sentence words
        if (/(?:style|width|height|min-width|max-height|display|gap|flex|align|justify|overflow|margin|padding)\s*:/i.test(rawT) && !/[A-Z][a-z]{2,}\s+[a-z]{2,}\s+[A-Z]/.test(rawT)) continue;
      }
      if (!sink) {
        const apiArg = inCallArg(rel, tok, NAMED_APIS);
        if (apiArg >= 0) continue;
        let helperHit = false;
        for (const [hname, argIdxs] of helpers) {
          const a = inCallArg(rel, tok, [hname]);
          if (a >= 0 && argIdxs.has(a)) { helperHit = true; break; }
        }
        if (helperHit) continue;
      }
      const id = skipSinkId(tok.at);
      if (id && DATA_SINK.has(id)) continue;
      if (ALLOW.some((a) => dec.trim() === a)) continue;
      if (/^[A-Za-z0-9_./:\[\]+-]+$/.test(joined.trim())) continue; // identifiers, paths, selectors, formats, key combinations
      if (/^var\(--/.test(dec.trim())) continue; // a CSS variable value, never shown
      if (isClassList(dec)) continue; // a CSS class list from the stylesheets, never shown as text
      const shown = text.replace(/\s+/g, ' ').trim().slice(0, 70);
      findings.push(`${rel}:${tok.line}: ${sink ? `bare ${sink}` : tok.kind === 'tpl' ? 'inverted template' : 'inverted literal'} "${shown}"`);
    }
  }
  // (1) the broken attribute form: title="" + tr("...") + " inside a template.
  const lineAt = (src, at) => { let n = 1; for (let i = 0; i < at && i < src.length; i++) if (src[i] === '\n') n++; return n; };
  for (const rel of files) {
    if (rel.startsWith('tests') || rel === 'i18n.js') continue;
    const src = sources.get(rel);
    for (const m of src.matchAll(/="" \+ tr\(/g)) {
      const after = src.slice(m.index);
      if (!/="" \+ tr\([^)]*\) \+ ">/.test(after.slice(0, 400))) continue;
      findings.push(`${rel}:${lineAt(src, m.index)}: broken attribute ${after.slice(0, 40)}`);
    }
  }
  return findings;
}

function scanShell() {
  const html = fs.readFileSync(path.join(webui, 'shell.html'), 'utf8');
  const findings = [];
  for (const m of html.matchAll(/<(span|div|button|p|h1|h2|h3|summary|label|option|title)[^>]*>([^<]{2,})</g)) {
    const tag = m[0];
    const text = m[2].trim();
    if (!text || !/[A-Za-z]/.test(text)) continue;
    if (tag.includes('data-i18n')) continue;
    if (/^\$\{/.test(text) || text.startsWith('/*')) continue;
    if (ALLOW.some((a) => text === a)) continue;
    if (text === 'fLLM' || text === '0' || /^\d+(\.\d+)?$/.test(text)) continue;
    findings.push(`shell.html: <${m[1]}> "${text.slice(0, 60)}"`);
  }
  return findings;
}

function scanNative() {
  const findings = [];
  for (const file of listDir(nativeSrc, '.rs')) {
    const rel = path.relative(nativeSrc, file);
    const base = path.basename(file);
    if (base === 'i18n.rs') continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btext\("((?:[^"\\]|\\.)*)"\)/g)) {
      const text = m[1];
      if (!/[A-Za-z]/.test(text) || text.trim().length < 2) continue;
      if (ALLOW.some((a) => text.trim() === a)) continue;
      findings.push(`${rel}: text("${text.slice(0, 60)}")`);
    }
  }
  return findings;
}

const CODEISH = new Set(['${NAME}', '.gguf', '.jsonl', '.safetensors', '/metrics', '.fllm/memory.md', '0 selected', '0/8 busy', 'A', 'CPU', 'Down', 'Enter', 'F32']);

function decodeEntities(s) {
  return s.replace(/&amp;/g, '&').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

/** Every catalogue key the code or the page actually uses (single source for the used-key test). */
function usedKeys() {
  const used = new Set();
  const enKeysJsForTernary = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
  const html = fs.readFileSync(path.join(webui, 'shell.html'), 'utf8');
  for (const m of html.matchAll(/data-i18n(?:-[a-z]+)*="([^"]*)"/g)) {
    const k = decodeEntities(m[1]);
    if (!CODEISH.has(k)) used.add(k);
  }
  for (const m of html.matchAll(/data-i18n(?:-[a-z]+)*='([^']*)'/g)) {
    const k = decodeEntities(m[1]);
    if (!CODEISH.has(k)) used.add(k);
  }
  for (const file of listDir(webui, '.js')) {
    const rel = path.relative(webui, file);
    if (rel === 'i18n.js' || rel.startsWith('tests')) continue;
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*"((?:[^"\\]|\\.)*)"/g)) used.add(JSON.parse(`"${m[1]}"`));
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(\s*'([^']*)'/g)) used.add(m[1]);
    for (const m of src.matchAll(/\btr(?:Plural)?\s*\(([^()]*(?:\([^()]*\))?[^()]*)/g)) {
      const first = m[1].split(',')[0];
      for (const q of first.matchAll(/'([^']*)'|"((?:[^"\\]|\\.)*)"/g)) {
        const key = q[1] !== undefined ? q[1] : (() => { try { return JSON.parse(`"${q[2]}"`); } catch { return q[2]; } })();
        if (enKeysJsForTernary.has(key)) used.add(key);
      }
    }
    if (rel === 'markdown.js') {
      for (const m of src.matchAll(/\bL\s*\(\s*'([^']*)'/g)) used.add(m[1]);
    }
    {
      const enKeysJs = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
      for (const tok of tokenize(src)) {
        if (tok.kind === 'tpl') {
          const tmpl = tok.pieces.map((pc, idx) => (idx ? `{${idx - 1}}` : '') + pc).join('');
          if (enKeysJs.has(tmpl)) used.add(tmpl);
        } else {
          const key = decode(tok.raw);
          if (enKeysJs.has(key)) used.add(key);
        }
      }
    }
    // Keys looked up by value (tr(x), tr(s.desc), tr(m.category), tr(note), a starter, a preset
    // name): the literal that spells the key stands in a named table or object above, and the
    // token walk collects every literal that is a catalogue key, so such a key counts as used
    // exactly when its literal stands in the code. A key nobody spells and no server sends is
    // unused, and the test is red for it.
  }
  const trHelpers = new Set();
  const nativeFiles = [];
  for (const file of listDir(nativeSrc, '.rs')) {
    const base = path.basename(file);
    if (base === 'i18n.rs') continue;
    nativeFiles.push(file);
  }
  const fnHead = /fn\s+(\w+)\s*(?:<[^>]*>)?\s*\(([^)]*)\)/g;
  for (const file of nativeFiles) {
    const src = fs.readFileSync(file, 'utf8');
    for (const m of src.matchAll(fnHead)) {
      const params = m[2].split(',').map((x) => x.trim().split(/[:\s]/)[0]).filter((x) => /^[A-Za-z_]\w*$/.test(x));
      if (!params.length) continue;
      const after = src.slice(m.index + m[0].length);
      const brace = after.indexOf('{');
      if (brace < 0 || brace > 500) continue;
      let body = after.slice(brace, brace + 8000);
      const cut = body.indexOf('\n}');
      if (cut >= 0) body = body.slice(0, cut);
      for (const p of params) {
        if (body.includes('i18n::tr(' + p + ',') || body.includes('i18n::tr(' + p + ')') ||
            body.includes('i18n::tr(&' + p + ',') || body.includes('i18n::tr(&' + p + ')') ||
            body.includes('i18n::tr(' + p + '.') || body.includes('i18n::tr(&' + p + '.')) {
          trHelpers.add(m[1]);
        }
      }
      if (body.includes('i18n::tr(label') || body.includes('i18n::tr(&label') ||
          body.includes('i18n::tr(title') || body.includes('i18n::tr(&title') ||
          body.includes('i18n::tr(s,') || body.includes('i18n::tr(&s,')) {
        trHelpers.add(m[1]);
      }
    }
  }
  const enKeysForHelpers = new Set(Object.keys(JSON.parse(fs.readFileSync(path.join(webui, 'i18n/en.json'), 'utf8'))));
  const isIdentChar = (ch) => /[A-Za-z0-9_]/.test(ch || ' ');
  const helperLiterals = (src, h) => {
    const out = [];
    let from = 0;
    while (true) {
      const i = src.indexOf(h + '(', from);
      if (i < 0) break;
      from = i + h.length + 1;
      if (isIdentChar(src[i - 1])) continue;
      let depth = 1;
      let j = i + h.length + 1;
      while (j < src.length && depth > 0) {
        const ch = src[j];
        if (ch === '"') {
          let k = j + 1;
          let lit = '';
          while (k < src.length && src[k] !== '"') {
            if (src[k] === '\\') { lit += src[k] + (src[k + 1] || ''); k += 2; } else { lit += src[k]; k++; }
          }
          if (lit) {
            let key = lit;
            try { key = JSON.parse('"' + lit + '"'); } catch { /* raw */ }
            out.push(key);
          }
          j = k + 1;
          continue;
        }
        if (ch === '(') depth++;
        else if (ch === ')') depth--;
        j++;
      }
    }
    return out;
  };
  for (const file of nativeFiles) {
    const src = fs.readFileSync(file, 'utf8');
    const parseRust = (raw) => {
      const key = raw.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, h) => String.fromCodePoint(parseInt(h, 16)));
      try { return JSON.parse('"' + key + '"'); } catch { return key; }
    };
    for (const m of src.matchAll(/\btr(?:_plural)?\s*\("((?:[^"\\]|\\.)*)"/g)) used.add(parseRust(m[1]));
    for (const m of src.matchAll(/\btext_in\([^,]+,\s*"((?:[^"\\]|\\.)*)"/g)) used.add(parseRust(m[1]));
    for (const h of trHelpers) {
      for (const lit of helperLiterals(src, h)) {
        if (enKeysForHelpers.has(lit)) used.add(lit);
      }
    }
    {
      let i = 0;
      while (i < src.length) {
        const c = src[i];
        if (c === '/' && src[i + 1] === '/') { while (i < src.length && src[i] !== '\n') i++; continue; }
        if (c === '/' && src[i + 1] === '*') { const e = src.indexOf('*/', i + 2); i = e < 0 ? src.length : e + 2; continue; }
        if (c === "'") {
          let j = i + 1;
          if (src[j] === String.fromCharCode(92)) j += 2;
          else if (j < src.length && src[j] !== '\n') j += 1;
          if (src[j] === "'") { i = j + 1; continue; }
          i++;
          continue;
        }
        if (c === '"') {
          let j = i + 1;
          let raw = '';
          let closed = false;
          while (j < src.length) {
            if (src[j] === String.fromCharCode(92)) { raw += src[j] + (src[j + 1] || ''); j += 2; continue; }
            if (src[j] === '"') { closed = true; break; }
            raw += src[j];
            j++;
          }
          if (closed) {
            let key = raw.replace(/\\u\{([0-9a-fA-F]{1,6})\}/g, (_, h) => String.fromCodePoint(parseInt(h, 16)));
            try { key = JSON.parse('"' + key + '"'); } catch { key = raw; }
            if (enKeysForHelpers.has(key)) used.add(key);
          }
          i = closed ? j + 1 : j;
          continue;
        }
        i++;
      }
    }
  }
  const SERVER_SENTENCES = new Set([
    'Claude Code (Anthropic Messages API): environment variables or .claude/settings.local.json',
    'Codex CLI (OpenAI Responses API): a profile file with the provider',
    'OpenCode (OpenAI-compatible): opencode.json',
    'Aider (OpenAI-compatible): .aider.conf.yml and a model metadata file',
    'Continue (VS Code, JetBrains): config.yaml with a chat and an autocomplete model',
    'Cline, Roo Code, Kilo Code (VS Code extensions): the three fields to fill in',
    'pi coding agent (OpenAI-compatible): models.json in ~/.pi/agent, our fllm provider',
    'Hermes Agent (OpenAI-compatible): a named fllm provider in ~/.hermes/config.yaml',
    'OpenClaw (OpenAI-compatible): models.providers.fllm in ~/.openclaw/openclaw.json',
    'oh-my-pi (omp, OpenAI-compatible): an fllm provider in ~/.omp/agent/models.yml',
    'OpenAI Python/JS SDK and anything that reads OPENAI_BASE_URL',
    'Anthropic Python/JS SDK and anything that reads ANTHROPIC_BASE_URL',
    'Tasks run only while the app is running; a run missed while it was closed is not made up.',
    'Claude Code sends the tool list and instructions of a full coding session (about 12,000 tokens, more with MCP servers or long CLAUDE.md files), so start the server with --ctx 32768 or more.',
    'Requests for any claude-* model name that the server does not serve are answered by the loaded model.',
    'A key in the file is stored in clear text; the environment lines keep it out of the file.',
    'Other OpenAI-compatible service',
    'Ollama server',
    'LM Studio server',
    'vLLM server',
    'llama.cpp server',
    'Ollama Cloud',
    'Google Gemini',
    'x86: FP16 means F16C conversion; BF16 and AMX are not probed',
  ]);
  for (const k of SERVER_SENTENCES) used.add(k);
  used.add('catalogue.help');
  return used;
}

module.exports = { scanWeb, scanShell, scanNative, usedKeys };
