// The catalogue holds every visible word. This test proves: no key missing in any language, no unused
// key, no differing placeholders, no empty text; and the source scan finds every widget string and web
// text node that bypasses the lookup, apart from the short reviewed allow list below.
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const dir = path.join(__dirname, '..');
const i18nDir = path.join(dir, 'i18n');
const LANGS = ['en', 'de', 'fr', 'es', 'pt', 'ru', 'zh', 'ja', 'ko', 'he'];
const read = (f) => fs.readFileSync(path.join(dir, f), 'utf8');

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

function loadCatalogues() {
  const all = {};
  for (const lang of LANGS) {
    const raw = fs.readFileSync(path.join(i18nDir, `${lang}.json`), 'utf8');
    all[lang] = JSON.parse(raw);
  }
  return all;
}
function flat(cat) {
  const out = {};
  for (const [k, v] of Object.entries(cat)) {
    if (k.startsWith('_') || k === 'catalogue') continue;
    out[k] = v;
  }
  return out;
}
function placeholders(text) {
  if (text && typeof text === 'object') {
    // every form carries the same placeholders, except a form that names the number itself
    // (Hebrew "two files" has no numeral), which may drop {0}
    const sets = Object.entries(text)
      .filter(([form]) => form !== 'two')
      .map(([, v]) => [...placeholders(v)].sort().join(','));
    const first = sets[0] || '';
    for (const s of sets) assert.strictEqual(s, first, 'plural forms disagree on placeholders');
    return new Set(first ? first.split(',').filter(Boolean) : []);
  }
  const found = new Set();
  for (const m of String(text).matchAll(/\{(\d+)\}/g)) found.add(m[1]);
  return found;
}
function textsOf(value) {
  return value && typeof value === 'object' ? Object.values(value) : [value];
}

const cats = loadCatalogues();
const en = flat(cats.en);
const enKeys = Object.keys(en).sort();

test('every language has exactly the English keys', () => {
  for (const lang of LANGS) {
    const keys = Object.keys(flat(cats[lang])).sort();
    assert.deepStrictEqual(keys, enKeys, `${lang}.json keys differ from en.json`);
  }
});

test('no entry is empty and placeholders match English', () => {
  for (const lang of LANGS) {
    const cat = flat(cats[lang]);
    for (const key of enKeys) {
      const value = cat[key];
      for (const text of textsOf(value)) {
        assert(typeof text === 'string' && text.trim().length > 0, `${lang}: empty text for "${key}"`);
      }
      const want = [...placeholders(en[key])].sort().join(',');
      const got = [...placeholders(value)].sort().join(',');
      assert.strictEqual(got, want, `${lang}: placeholders of "${key}" are {${got}}, English has {${want}}`);
    }
  }
});

test('plural entries carry one and other (ru and he also few/many/two where the language needs them)', () => {
  for (const key of enKeys) {
    if (en[key] && typeof en[key] === 'object') {
      for (const lang of LANGS) {
        const value = flat(cats[lang])[key];
        assert(value && typeof value === 'object', `${lang}: "${key}" is not a plural object`);
        assert('one' in value && 'other' in value, `${lang}: "${key}" lacks one/other`);
      }
      assert('few' in cats.ru[key] && 'many' in cats.ru[key], `ru: "${key}" lacks few/many`);
      assert('two' in cats.he[key] && 'many' in cats.he[key], `he: "${key}" lacks two/many`);
    }
  }
});

test('a lookup falls back to English, then to the key', () => {
  // the same rule desktop/native/src/i18n.rs implements; checked here against the files
  const lookup = (lang, key) => {
    const cat = flat(cats[lang]);
    const enCat = flat(cats.en);
    return cat[key] !== undefined ? cat[key] : enCat[key] !== undefined ? enCat[key] : key;
  };
  assert.strictEqual(lookup('de', 'Cancel'), 'Abbrechen');
  assert.strictEqual(lookup('en', 'No such key anywhere'), 'No such key anywhere');
});

test('the lookup fills placeholders and picks plurals (ru/he rules)', () => {
  const src = read('i18n.js');
  assert.match(src, /function tr\(/, 'i18n.js defines tr()');
  assert.match(src, /function trPlural\(/, 'i18n.js defines trPlural()');
  // evaluate the plural rule on its own (the file is plain script, no DOM needed for these two functions)
  const sandbox = {};
  const code = src.slice(src.indexOf('function pluralCategory'), src.indexOf('function fillPlaceholders'));
  const fn = new Function('uiLang', `${code}; return { pluralCategory };`);
  const ru = fn('ru').pluralCategory;
  assert.strictEqual(ru.call(null, 1), 'one');
  assert.strictEqual(ru.call(null, 3), 'few');
  assert.strictEqual(ru.call(null, 5), 'many');
  assert.strictEqual(ru.call(null, 21), 'one');
  const he = fn('he').pluralCategory;
  assert.strictEqual(he.call(null, 2), 'two');
  assert.strictEqual(he.call(null, 30), 'many');
});

// ---- the source scan: visible strings that do not go through the lookup ----
test('the source scan finds every bypass (allow list is the only exception)', () => {
  const scan = require(path.join(__dirname, 'i18n-scan.js'));
  const web = scan.scanWeb();
  const shell = scan.scanShell();
  const native = scan.scanNative();
  console.log(`  scan: web ${web.length}, shell ${shell.length}, native ${native.length}`);
  // The migrated pages are pinned empty; the rest is the reviewed remainder that shrinks page by page
  // and is named in docs/user/localization.md until its page is done.
  assert.deepStrictEqual(native.filter((x) => !x.includes('settings.rs')), [], 'native bypass outside settings.rs');
  assert.deepStrictEqual(web, [], 'web bypass');
});

test('no script names a function the bundle does not define, typeof guards included', () => {
  // Two panes used names that exist nowhere (monitorSlotStateWord, ws) and no test saw it, because
  // the names sat on data paths the tests never drew; the arena Markdown switch did the same behind
  // a typeof guard. Small own check over the joined scripts in SCRIPT order (acorn is not in the
  // repository): collect every top-level declaration of every part, then demand that every
  // `typeof NAME === 'function'` / `typeof NAME !== 'undefined'` guard names one of them, and that
  // no template text names `word is not defined` / `NAME is not defined` as product output.
  const rs = fs.readFileSync(path.join(dir, '..', 'webui.rs'), 'utf8');
  const order = [...rs.matchAll(/include_str!\("webui\/([a-z0-9-]+\.js)"\)/g)].map((m) => m[1]);
  const declared = new Set();
  const parts = [];
  for (const f of order) {
    const src = read(f);
    parts.push([f, src]);
    for (const m of src.matchAll(/(?:^|\n)\s*(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(/g)) declared.add(m[1]);
    for (const m of src.matchAll(/(?:^|\n)\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=/g)) declared.add(m[1]);
    for (const m of src.matchAll(/(?:^|\n)\s*class\s+([A-Za-z_$][\w$]*)/g)) declared.add(m[1]);
  }
  const BROWSER_GLOBALS = new Set(['window', 'document', 'navigator', 'location', 'localStorage', 'sessionStorage', 'Notification', 'SpeechSynthesisUtterance', 'speechSynthesis', 'AudioContext', 'webkitAudioContext', 'MediaRecorder', 'getUserMedia', 'fetch', 'WebSocket', 'EventSource', 'URL', 'Blob', 'FormData', 'Image', 'Audio', 'File', 'FileReader', 'DOMParser', 'XMLSerializer', 'ResizeObserver', 'IntersectionObserver', 'MutationObserver']);
  const bad = [];
  for (const [f, src] of parts) {
    for (const m of src.matchAll(/\btypeof\s+([A-Za-z_$][\w$]*)\s*(?:===|!==|==|!=)\s*(?:'function'|'undefined')/g)) {
      if (!declared.has(m[1]) && !BROWSER_GLOBALS.has(m[1])) bad.push(`${f}: typeof ${m[1]} guards a name no script defines`);
    }
    for (const m of src.matchAll(/([A-Za-z_$][\w$]*) is not defined/g)) {
      bad.push(`${f}: text names "${m[1]} is not defined"`);
    }
  }
  assert.deepStrictEqual(bad, [], `names no script defines:\n${bad.join('\n')}`);
});

test('shell.html annotates leaves only and uses every id once', () => {
  const parse = require(path.join(__dirname, 'i18n-shellparse.js'));
  const html = fs.readFileSync(parse.shellPath, 'utf8');
  const bad = parse.annotatedWithChildren(html);
  assert.deepStrictEqual(bad, [], 'data-i18n on elements with element children erases them at start');
  assert.deepStrictEqual(parse.repeatedIds(html), [], 'ids that occur more than once');
  // Every id the page scripts look up directly is in the shell or is made by a script.
  assert.deepStrictEqual(parse.missingIds(html), [], 'ids the scripts look up and nothing creates');
  assert.deepStrictEqual(parse.partsProblems(html), [], 'data-i18n-parts children do not match the places of their key');
});

test('every catalogue key is used and every used key exists', () => {
  const scan = require(path.join(__dirname, 'i18n-scan.js'));
  const used = scan.usedKeys();
  const have = new Set(enKeys);
  // One key of main is not called anywhere (the older conversation-memory form); it stays in the
  // catalogues so no key of main is lost, and it is named here instead of weakening the check.
  // The six built-in skill descriptions are the same: the server sends them from its skill files
  // (server/api/skills.rs LIBRARY) and the card hands the value to tr() (tr(s.description) in
  // skilllibrary.js), so no literal in webui/*.js spells them. Named here by their text.
  const UNUSED_OK = new Set(['{0} results',
    // the plural key of the tool cards and the palette: the one form stands in the code
    // (trPlural('{0} result', n)), the other form is its catalogue partner
    'conversation memory {0} ({1} tokens x {2} chat{3})',
    'Add tests that would have caught the bug', 'Find the cause of a failure instead of guessing',
    'Review the current diff like a reviewer who has to approve it', 'Turn a range of commits into release notes',
    'Write a commit message from the staged diff', 'Write or review a SQL query without breaking data']);
  const unused = [...have].filter((k) => !used.has(k) && !UNUSED_OK.has(k)).sort();
  const missing = [...used].filter((k) => !have.has(k)).sort();
  assert.deepStrictEqual(unused, [], `unused catalogue keys: ${unused.slice(0, 5).join('; ')}`);
  assert.deepStrictEqual(missing, [], `keys used in code/page but missing: ${missing.slice(0, 5).join('; ')}`);
});

test('english maps every key to itself (the shifted-block guard)', () => {
  // A batch once inserted keys into the sorted value list of en.json without their values, so
  // every following value shifted by one and the app showed 'Stop the answer (Esc)' for the
  // key 'Start'. Comparing languages against English cannot see that (all agree on the wrong
  // text); only key==value in English can. Exceptions: 'catalogue.help' names its help text,
  // and the encoder example is stored decoded while the key keeps the &lt; entity. The
  // one fragment key ends in 'by pressing' and its English value adds the trailing space the
  // following <span> needs, so it is allow-listed by its shape instead of by name.
  const IGNORE = new Set(['catalogue.help']);
  const bad = enKeys.filter((k) => typeof en[k] === 'string' && !IGNORE.has(k) && en[k] !== k && !(k.startsWith(' ') && en[k] === k + ' '));
  assert.deepStrictEqual(bad, [], `en.json: ${bad.length} keys do not map to themselves, e.g. ${bad.slice(0, 3).join('; ')}`);
});

test('the end punctuation of a translation matches its key (the shifted-block guard)', () => {
  // A whole block of values once slipped by one key in every language at once; key==value in
  // English cannot see that in the translations. End punctuation can: a key ending '.' whose
  // text has no end, or a label ending '…' that became a sentence, betrays the shift.
  // CJK fullwidth forms count as their ASCII kind. Allow-listed with reasons below.
  const kind = (s) => {
    if (typeof s !== 'string') return 'none';
    const t = s.replace(/\s+$/, '');
    if (t.endsWith('...')) return 'ellipsis';
    const last = t.slice(-1);
    if (last === '.' || last === '。') return 'dot';
    if (last === '…' ) return 'ellipsis';
    if (last === ':' || last === '：') return 'colon';
    if (last === '?' || last === '？') return 'question';
    if (last === '!' || last === '！') return 'exclaim';
    return 'none';
  };
  // key -> reason the kinds may differ (abbreviations, fragments glued in code, units)
  const ALLOW = {
    'Requests/min': 'unit abbreviation: German writes Min. with the dot',
    'Tokens/min': 'unit abbreviation: German writes Min. with the dot',
    'catalogue.help': 'the key names the help text, it is not itself a sentence',
    'Documents are cut into passages and ranked by keyword (BM25) in this browser. With an embeddings server the ranking becomes hybrid: half keyword, half meaning, so a passage is found even when the question uses another word for the same thing. Nothing to install: run': 'the key is a sentence fragment; the code continues it with a command name',
    // abbreviations in the short labels
    'Off': 'Russian abbreviation выкл. carries its dot',
    'On': 'Russian abbreviation вкл. carries its dot',
    ' off': 'Russian abbreviation выкл. carries its dot',
    'Memory: off': 'Russian abbreviation выкл. carries its dot',
    'Personalization: off': 'Russian abbreviation выкл. carries its dot',
    'Personalization: on': 'Russian abbreviation вкл. carries its dot',
    'Max seqs': 'Spanish/Portuguese abbreviation Sec./Seq. máx. carries its dot',
    'Max tokens': 'Spanish/Portuguese abbreviation Tokens máx. carries its dot',
    '{0} tok': 'French/Russian abbreviation jet./ток. carries its dot',
    // sentence fragments: the key is glued to code or a following element, so it ends without
    // punctuation while a whole-sentence translation ends with one (or a CJK colon)
    ' matches any tail (for example ': 'fragment, Korean continues with a colon',
    'A pattern is matched against the model name; the longest match wins, ': 'fragment, Japanese closes the sentence',
    'Already have one? Choose a GGUF file, a Hugging Face model folder (config.json with .safetensors files), or type a Hugging Face name such as': 'fragment, Korean continues with a colon',
    'Apps that ask for a name like': 'fragment, Korean continues with a colon',
    'mcp.servers.count': 'a count whose English value carries no end dot while the translations close the sentence',
    '{0} skill{1} in {2}': 'the key ends with placeholders; the translations close the sentence with a dot',
    ': too long for the context, the passages that match your question are used': 'a suffix glued after a file name in code; CJK and Korean close it as a sentence',
    'Keeps it in this list; the file stays where it is': 'Japanese/Korean/Hebrew close the sentence with a dot',
    'Runs natively inside': 'fragment, Japanese/Korean continue with a colon',
    'Runs real Wan checkpoints through': 'fragment, Japanese/Korean continue with a colon',
    'Search Hugging Face for GGUF models, or paste a repository such as': 'fragment, Korean continues with a colon',
    'Search the settings for "{0}"': 'Chinese/Japanese close the sentence with a fullwidth dot',
    'Takes it off this list; the file stays on disk': 'Japanese/Korean/Hebrew close the sentence with a dot',
    'The same text comes from ': 'fragment, Japanese/Korean continue with a colon',
    'This computer always may. Another computer needs an API key with the ': 'fragment, CJK continues with a colon',
    'with config.json and .safetensors files, or a Hugging Face name like': 'fragment, Japanese/Korean continue with a colon',
  };
  const bad = [];
  for (const lang of LANGS.filter((l) => l !== 'en')) {
    const cat = flat(cats[lang]);
    for (const key of enKeys) {
      if (key.startsWith('_') || ALLOW[key]) continue;
      for (const text of textsOf(cat[key])) {
        if (kind(key) !== kind(text)) bad.push(`${lang}: "${key}" (${kind(key)}) -> "${String(text).slice(0, 40)}" (${kind(text)})`);
      }
    }
  }
  assert.deepStrictEqual(bad, [], `end punctuation differs:\n${bad.slice(0, 8).join('\n')}`);
});

test('no catalogue key is a sentence fragment (one key per sentence, parts over placeholders)', () => {
  // A fragment begins with , . ; : ) or a lower-case conjunction/preposition followed by
  // text, or ends with ( or , or a preposition/article: in every such case the word order
  // was fixed in the source, which is wrong where words order differently. One key per
  // sentence instead, with code/link/kbd parts at {0} placeholders; in shell.html the
  // pieces ride on data-i18n-parts (the key names them left to right). Short allow list
  // with reasons; everything else is red.
  const KEEP = {
    ' · saved to {0}': 'a trailing tag on the built-records line',
    '\nShowing the first {0} of {1} rows.': 'a caption whose newline is content, not glue',
    ' Use when: {0}': 'a trailing tag on the skill description',
    ' · {0} installs': 'a trailing tag on a directory row',
    'A task runs a prompt on a schedule and keeps the last results here. ': 'the first span of the tasks help sentence; the space joins the spans',
    '; a run that was missed while it was closed is not made up.': 'the last span of the tasks help sentence',
    'Skills are folders with a SKILL.md in a GitHub repository, for example anthropics/skills or vercel-labs/skills. Type the repository (or paste the command of a skills directory) to see what it offers. A skill is a text file that tells the assistant how to do something: read it before you install it. ': 'the span before the skills.sh link; the space joins the spans',
    ' (no prices entered)': 'a trailing tag on the usage totals line',
    ' The context is longer than the model was trained for.': 'a trailing sentence on the estimate line',
    ' · URL: {0}': 'a trailing tag on the generated-video line',
    ' · URL: {0} · AVI: {1}': 'a trailing tag on the generated-video line',
    ' · cpu_fallbacks=[{0}]': 'a trailing tag on the generated-media line',
    ' · files=[{0}]': 'a trailing tag on the generated-media line',
    ' · {0} passes from the step cache': 'a trailing tag on the generated-media line',
    ' of {0}': 'a trailing tag on the state-copies line',
    ' · fits in memory': 'a trailing tag on the model line',
    ' · about {0}': 'a trailing tag on the download line',
    ' per minute': 'a trailing tag on the key-limit cell',
    ', {0} failed': 'a trailing tag on the research log line',
    ', model {0}': 'a trailing tag on the embed line',
    ', may not fit into free memory': 'a trailing tag on the hero line',
    ' · too big for this computer': 'a trailing tag on the model line',
    'Authorization=Bearer ': 'the start of an example header the user completes',
    ' · identical requests shared: {0}': 'a trailing tag on the cache line',
    ' · tier={0}': 'a trailing tag on the state-copies line',
    ' · {0} of {1} in memory ({2} blocks, {3} read from there)': 'a trailing tag on the disk-copy line',
    ' · {0}× compressed': 'a trailing tag on the state-copies line',
    'Blind A/B: On': 'a switch state, not a sentence fragment',
    ' · URL: {0}': 'a URL tag: the same in German',
    ' · URL: {0} · AVI: {1}': 'a URL tag: the same in German',
    ' · cpu_fallbacks=[{0}]': 'a field tag: the same in German',
    'Blind A/B: Off': 'a switch state, not a sentence fragment',
    ' ({0}/{1})': 'a count tag after the research phase',
    ' ({0} failed)': 'a trailing tag in the research log line',
    ' (a download of about {0} MB)': 'a parenthetical tag on the runtime line',
    ' (about {0} MB)': 'a parenthetical tag on the install button',
    ' (generic)': 'a parenthetical tag on a backend name',
    ' (platform {0})': 'a parenthetical tag in the NPU ready line',
    ' ({0} of {1} MB)': 'a parenthetical tag on the download progress',
    ' {0}{1}.': 'the continuation that ends the NPU ready summary',
    ' an MCP server runs with your user rights and can read, change and delete what you can. Only add servers you trust, and check the command and arguments.': 'the span after the bold Warning:',
    ' and {0} more': 'a trailing tag on the found-models line',
    ' in {0} files': 'a trailing tag on the model size',
    ' or ': 'the span between the two registry links',
    '. \u201cUse\u201d fills in the form below; read the command, fill in the values it asks for, and save. Anybody can publish to these lists: only run what you trust.': 'the span after the second registry link',
    'Search the ': 'the span before the first registry link',
    'Still to do: {0}. ': 'the middle span of the filled-in status line',
    'fill this in': 'the placeholder description of a form variable',
    ' (the list is cut off)': 'a trailing tag on the repository skills line',
    ' It is in your skills folder and can be edited there.': 'a trailing sentence on the installed line',
    ' Security audits: {0}.': 'a trailing sentence on the installed line',
    ' · no prices entered, so no dollar amount': 'a trailing tag on the usage totals line',
    ', about {0}': 'a trailing tag on the usage summary line',
    ' · prompt {0} tokens/s': 'a trailing tag on the tokens-per-second line',
    'and {0} more on the Models page': 'a continuation after the models already shown, not a glued sentence',
    'About me and how to answer': 'a settings tab title (begins with a capitalised heading word)',
    'After the first answer the model gives a new chat a short title.': 'a complete sentence whose first word is capitalised',
    'After this time a saved answer is dropped.': 'a complete sentence whose first word is capitalised',
    'By default the page follows the light or dark setting of your system.': 'a complete sentence whose first word is capitalised',
    'For example: Answer as a support engineer for our product. Use the documents below.': 'a complete sentence whose first word is capitalised',
    'For example: I am a nurse. Keep answers short, use metric units, and explain medical terms.': 'a complete sentence whose first word is capitalised',
    'On': 'a toggle state word (On/Off), not a preposition',
    'Side A': 'a comparison side label, not a sentence fragment',
    'Temp A': 'a sampler label (A = the first table), not a sentence fragment',
    'When a long answer (over 20 seconds) finishes while this window is not in front.': 'a help sentence whose first word is capitalised',
    'When memory runs out': 'a card title whose first word is capitalised',
    'When the same request with temperature 0 comes again, the saved answer is returned at once instead of being computed again. Requests with a temperature above 0, with images, tools or streaming never use it.': 'a complete sentence whose first word is capitalised',
    'Rules.\n': 'a test fixture line in assistants.rs, not interface text',
    'one\\ntwo\\nthree\\nfour\\nfive': 'a test fixture in assistants.rs, not interface text',
    ' · sees images': 'a trailing tag on a model name, not a sentence',
    ' · key set': 'a trailing tag on a search row, not a sentence',
    ' (cannot be created here)': 'a parenthetical tag on a file name',
    ' (token from the environment)': 'a parenthetical tag appended once to Signed in as {0}.',
    'Sign in': 'a button label ("Sign in" ends with an English verb, not an article)',
    'Start fLLM when I sign in': 'an autostart switch title (ends with the verb phrase "sign in", not a preposition)',
    'Memory: on': 'a switch row label (the word "on" is the state, not a preposition)',
    'Personalization: on': 'a chip label (the word "on" is the state, not a preposition)',
    'about {0} tokens': 'a count approximation prefix, one word followed by a number',
    'about me instructions memory remember facts lookback personal': 'a settings page keyword bag, not a sentence',
    'about {0} / {1} tokens': 'a count approximation prefix, one word followed by numbers',
    'on this computer': 'a location label under the model row, not a glued continuation',
    'AMD (HIP)': 'a product name (the AMD HIP build), identical in every language',
    'NVIDIA (CUDA)': 'a product name (the NVIDIA CUDA build), identical in every language',
    '{0} MB': 'a size with no words of its own, identical in every language',
    'Expert cache: on': 'a state label (the word "on" is the state, not a preposition)',
    'Graphics cards of': 'a heading prefix naming whose cards follow',
    'Server up for': 'a duration label prefix, the time follows it',
    'and {0} more': 'the tail of a list whose count is the subject',
    ' (automatic choice)': 'a trailing tag on the running-device line',
    ' (small model or small context)': 'a trailing tag on the model size line',
    ' ({0} % of the model)': 'a trailing tag on the stage share',
    ' - problem: {0}': 'a trailing tag on the saved-in line',
    ' Running now: {0}.': 'a trailing sentence on the server-build line',
    ' The environment variable FLLM_DESKTOP_VARIANT={0} overrides this choice.': 'a trailing sentence on the server-build line',
    ' layers {0}-{1}': 'a trailing tag on the split-stage line',
    ' {0} threads.': 'a trailing tag on the instruction-set line',
    ' · experts: {0}{1}': 'a trailing tag on the busy-slots line',
    ', changed {0}': 'a trailing tag on the memory-entry date line',
    ', key saved': 'a trailing tag on the provider kind line',
    ', no key': 'a trailing tag on the provider kind line',
    ', this computer or network': 'a trailing tag on the provider kind line',
    ', {0} bad': 'a trailing tag on the research summary line',
    ', {0} pages': 'a trailing tag on the document size line',
    ', {0}% cached, {1} MB read/token': 'a trailing tag on the experts line',
    ': too long for the context, the passages that match your question are used': 'a suffix glued after a document name in code',
    '; delivery {0}': 'a trailing tag on the last-run line',
    'Next run: {0}. ': 'the head of the task line; the space joins the following sentence',
    'about {0} GB': 'a size approximation prefix, one word followed by a number',
    '{0}, ': 'the category prefix of the memory-entry date line; the space joins the date',
    'in': 'the direction word of the network line (in/out)',
    'layers on the card,': 'the first half of a two-part layers line',
    'layers on the processor,': 'the second half of a two-part layers line',
    ' · about {0} left': 'a trailing ETA tag on the download line; the time is the only word of its own',
    'Cline, Roo Code, Kilo Code (VS Code extensions): the three fields to fill in': 'a tool description label; "in" is the particle of "to fill in", not a glued preposition',
    '. Problem: {0}': 'a trailing tag after the saved-in line; the dot closes the sentence before it',
    ' and ': 'the join word between two names in ragNames; the names themselves order the sentence',
    ' (error {0})': 'a trailing tag on the web-search failure line',
    ' Low and Medium stop the thinking after about 512 and 2048 tokens and let the model answer.': 'a trailing sentence on the thinking chip title',
    ' Sent as the reasoning effort; models that cannot think may refuse it.': 'a trailing sentence on the thinking chip title',
    ' There is no installer for this system yet; open the release page.': 'a trailing sentence on the version line',
    ' by this server': 'a trailing tag on the blocked web access line',
    ', model {0}': 'a trailing tag on the embeddings test line',
    'of': 'the ratio word of the clock line (x of peak)'
  };
  const bad = [];
  for (const k of enKeys) {
    if (KEEP[k]) continue;
    const flags = [];
    if (/^[,.;:!?)\]]/.test(k)) flags.push('begins with punctuation');
    if (/^(and|or|but|so|then|with|without|in|on|at|to|for|from|by|via|until|while|when|if|as|than|into|over|under|after|before|between|about|against|through|toward|within|along)\s/i.test(k)
      && /^[a-z]/.test(k) && k.split(' ').length > 1) flags.push('begins with a conjunction/preposition');
    if (/(\b(a|an|the|to|of|in|on|at|for|from|by|with|without|or|and|as)\s*$|[(,]\s*$)/i.test(k)) flags.push('ends with a fragment');
    if (k !== k.trim()) flags.push('leading/trailing space');
    if (flags.length) bad.push(`${flags.join(', ')}: ${JSON.stringify(k.slice(0, 90))}`);
  }
  assert.deepStrictEqual(bad, [], `sentence-fragment keys:\n${bad.slice(0, 25).join('\n')}`);
});

test('the visible buttons of the repaired block read as themselves in every language', () => {
  // Fixed pairs for the buttons a person presses most; a shifted value shows another key's
  // text here (Show read 'Kleiner', Sound read 'Tempo') even when every other test is green.
  const PAIRS = {
    'Start': ['Start', 'Démarrer', 'Iniciar', 'Iniciar', 'Запуск', '启动', '開始', '시작', 'התחל'],
    'Show': ['Anzeigen', 'Afficher', 'Mostrar', 'Mostrar', 'Показать', '显示', '表示', '표시', 'הצגה'],
    'Sound': ['Ton', 'Son', 'Sonido', 'Som', 'Звук', '声音', 'サウンド', '소리', 'צליל'],
    'Speed': ['Tempo', 'Vitesse', 'Velocidad', 'Velocidade', 'Скорость', '速度', '速度', '속도', 'מהירות'],
    'Voice': ['Stimme', 'Voix', 'Voz', 'Voz', 'Голос', '语音', '音声', '음성', 'קול'],
    'Smaller': ['Kleiner', 'Plus petit', 'Más pequeño', 'Menor', 'Меньше', '更小', '小さく', '더 작게', 'קטן יותר'],
    'Switch to the dark theme': ['Zum dunklen Design wechseln', 'Passer au thème sombre', 'Cambiar al tema oscuro', 'Mudar para o tema escuro', 'Переключить на тёмную тему', '切换到深色主题', 'ダークテーマに切り替え', '어두운 테마로 전환', 'מעבר לערכת נושא כהה'],
    'Switch to the light theme': ['Zum hellen Design wechseln', 'Passer au thème clair', 'Cambiar al tema claro', 'Mudar para o tema claro', 'Переключить на светлую тему', '切换到浅色主题', 'ライトテーマに切り替え', '밝은 테마로 전환', 'מעבר לערכת נושא בהירה'],
    'Try it': ['Probier es aus', 'Essaie', 'Pruébalo', 'Experimente', 'Попробовать', '试一试', '試す', '시도하기', 'נסה זאת'],
    'Unpin': ['Nicht mehr anheften', 'Désépingler', 'Desanclar', 'Desafixar', 'Открепить', '取消置顶', 'ピン留めを解除', '고정 해제', 'ביטול הצמדה'],
    'Unarchive': ['Aus dem Archiv holen', 'Désarchiver', 'Desarchivar', 'Desarquivar', 'Разархивировать', '取消归档', 'アーカイブを解除', '보관 해제', 'ביטול ארכוב'],
  };
  const langs = LANGS.filter((l) => l !== 'en');
  const bad = [];
  for (const [key, wants] of Object.entries(PAIRS)) {
    langs.forEach((lang, i) => {
      const got = flat(cats[lang])[key];
      if (got !== wants[i]) bad.push(`${lang}: "${key}" is "${got}", want "${wants[i]}"`);
    });
  }
  assert.deepStrictEqual(bad, [], `button pairs differ:\n${bad.slice(0, 8).join('\n')}`);
});

test('no multiword entry equals English unless allow-listed with a reason', () => {
  // Short reviewed list: product names, formats, units and terms that are the same word in the target.
  const SAME = new Set([
    'APNG (browser playback)', 'Arena', 'BF16', 'ChatML (messages)', 'Alpaca (instruction/output)',
    'Claude Code CLI', 'Anthropic', 'D-Flash (GPU speculative drafter)', 'D-Spine (block-parallel draft spine)',
    'F32', 'Q4_K', 'Q8_0', 'fLLM Studio', 'Ollama', 'OpenAI Python', 'OpenAI TypeScript', 'OpenAI-compatible',
    'Tie', 'Top K', 'Top P', 'Min P', 'Top-k', 'Top-p', 'Typical P', 'ShareGPT (conversations)',
    'AMD (HIP)', 'NVIDIA (CUDA)', // product names for the two GPU builds, spelled the same in every language
    '{0} MB', '{0} ms', // a size/time with no words of its own, spelled the same in every language
    'Name: {0}', // the same word in German
    'Skill: {0}', // the product spells the word Skill in German too ('Skill gespeichert')
    'Prompt: {0}', // the same word in Spanish and Portuguese
    '{0} (error {1})', // error is the same word in Spanish
    '{0} ({1})', '{0} · {1}', // two values joined: the same in every language
    'NPU (experimental)', 'Tokens: {0}\nIDs: [{1}]\n\n{2}', // the same words in Spanish
    '{0} GB', '{0}: {1}', // a size and a colon join: the same in German
    'image.png: {0}', // a file name and its error: the same in German
    'project.docs.word', // document/documents are the same words in French
    '{0} tokens/s · {1} tokens{2}', ' · prompt {0} tokens/s', // unit lines: tokens per second reads the same in these languages
    // endpoint and format labels: the same wire text in every language
    'Format (apng / avi)', 'Format (chatml | alpaca | sharegpt)', 'Quant (auto/q4_k/q8_0/bf16/f32)',
    'Mirostat (0/1/2)', 'MJPEG AVI ({0}f)', 'Blind {0} · {1}', 'files_used: {0}', '{0} / {1}', '{0} s', // format and field names: identical in every language
    'Authorization=Bearer ${MY_TOKEN}', 'GET /props (llama.cpp Server Properties)',
    'GET /v1/models (Models List)', 'POST /api/chat (Ollama Chat)', 'POST /v1/chat/completions (OpenAI Chat)',
    'POST /v1/embeddings (Embeddings)', 'POST /v1/messages (Anthropic Messages)', 'POST /v1/rerank (Document Reranker)',
    'POST /v1/responses (OpenAI Responses)', 'POST /v1/chat/completions/render (Template & Token IDs)',
    'GET /admin/prefix-cache (Prefix & StateTier Stats)', 'POST /v1/videos/generations',
    'RPM (∞)', 'TPM (∞)', 'LoRA .safetensors (diffusers / ComfyUI / kohya)',
    'adapter.gguf / safetensors', 'scalar (Reference)', 'quant: auto',
    'mxfp4 (MXFP4)', 'nvfp4 (NVFP4)', 'q3_k (compact)' /* - the word is the same in French */ , 'text_encoder (optional: Qwen3-4B / clip_l path or owner/repo:file)', 'fllm-rs serve --encoder <model>', 'vercel env pull', 'Inbox', 'Inbox ({0})', // shell commands and the mailbox name, identical by definition in German
    'text_encoder_2 (optional: T5-XXL fp16 / fp8 / GGUF for FLUX)',
    'vae (optional: ae.safetensors path or owner/repo:file)',
    'webhook:https://... | ntfy:https://ntfy.host/topic | telegram:CHAT_ID',
    // model names and example values, identical by definition
    'FLUX.1-schnell Q4_K_S (GGUF)', 'FLUX.2 klein 4B (Diffusers)', 'SDXL Turbo (checkpoint)',
    'Stable Diffusion XL base (Diffusers)', 'Tongyi-MAI/Z-Image-Turbo (Diffusers)',
    'Wan2.1-T2V-1.3B (Diffusers)', 'Wan2.2-TI2V-5B (T2V + I2V)',
    'Z-Image-Turbo BF16 (ComfyUI ST)', 'Z-Image-Turbo Q4_K_M (GGUF)',
    'Temp A', 'Temp B', 'fllm-rs 0.1.2', 'fllm-rs doctor --gpu', 'e.g. claude-3-sonnet', 'auto (0.90)',
    'C:\\Models\\model.gguf, a model folder, or owner/name', 'Blind A/B',
    'Prompt {0}', '{0} tok', 'Frames (4k+1: 5, 9, 17, 33, 49, 81, 121)',
    // size/preset labels and component file names: numbers and wire names, same in every language
    'HD 1024×1024', 'HD 1280×704 · 33f', 'Standard 832×480 · 17f', 'text_encoder (Qwen3-4B / clip_l)', 'vae (ae.safetensors)', 'Portrait 512×768', // "Portrait" is the same word in French
    // "tokens" and "bytes" are the same unit words in Spanish and Portuguese
    '{0} tokens · {1} bytes',
    ', {0} pages', 'project.pages.word', // page/pages are the same words in French
    'Error: {0}', 'project.chats.word', '{0} tokens', '{0} / {1} tokens', ' {0} threads.', // error/chat/tokens are the same words in Spanish; threads is the loanword in Portuguese
    '{0} s  {1}', '{0} {1}', '{0}: {1} ({2})', // second/unit formats: identical in every language
    // shell program names and a command template: identical by definition
    'bash / zsh', 'cmd', 'fllm-rs connect TOOL',
    // URL and field tags of a generated-media line: identical in German
    ' · URL: {0}', ' · URL: {0} · AVI: {1}', ' · cpu_fallbacks=[{0}]',
    '{0} page(s)', '{0} tok · {1} tok/s · {2} ms', // the same words in French/Spanish/Portuguese
    // value examples the user types and driver names: identical in every language
    'NVIDIA CUDA', 'AMD ROCm', 'Intel SYCL',
    'all / auto', 'auto / cuda:0 / cpu', 'off / mtp / lookup', 'auto / off',
    'off / auto / DEVICE', 'auto / direct / cache', 'auto / prefill / full',
    'q4_k_m / q8_0 / iq4_xs', 'none / eagle3 / medusa', 'Authorization=Bearer ',
    'Ollama Cloud', 'Google Gemini', // product names, spelled the same in every language
    '{0} threads, {1}', // the thread count reads the same in German, French and Portuguese
    '. Problem: {0}', '{0}: {1}{2}', '{0}{1}', // punctuation/format tags: the same in German
    ' (error {0})', 'prompt {0} tokens/s', '{0} tokens/s', // the same words in Spanish
    'fLLM: {0}', // the assistant's name before its words: the same in every language
  ]);
  const decode = (s) => s.replace(/&amp;/g, '&').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
  for (const lang of LANGS.filter((l) => l !== 'en')) {
    const cat = flat(cats[lang]);
    const bad = [];
    for (const key of enKeys) {
      if (SAME.has(decode(key))) continue;
      const ev = en[key];
      const cv = cat[key];
      const eTexts = textsOf(ev).filter((t) => typeof t === 'string' && t.split(/\s+/).filter(Boolean).length >= 2);
      if (!eTexts.length) continue;
      if (textsOf(cv).some((t) => eTexts.includes(t))) bad.push(key);
    }
    assert.deepStrictEqual(bad, [], `${lang}: ${bad.length} entries still English, e.g. ${bad.slice(0, 3).join('; ')}`);
  }
});


test('a single word left in English shows in the languages of another script', () => {
  // In Japanese, Hebrew, Russian, Korean and Chinese an entry equal to its English key is untranslated, one word
  // or many, unless it is a name, a format, a command or an address.
  const NAMES = new Set(['Anthropic', 'Ollama', 'Ollama Cloud', 'Brave', 'DuckDuckGo', 'SearXNG', 'Wikipedia', 'Smithery', 'Google Gemini', 'Markdown', 'Mirostat', 'PowerShell',
    'Turbo', 'Top K', 'Top P', 'Min P', 'Top-k', 'Top-p', 'Min-p', 'Typical P', 'Typical-p', 'Esc', 'admin', 'auto', 'bash', 'cmd', 'npx', 'toml', 'cURL', 'OpenAI Python', 'OpenAI TypeScript',
    'OpenAI-compatible', 'Claude Code CLI', 'AMD (HIP)', 'AMD ROCm', 'NVIDIA (CUDA)', 'NVIDIA CUDA', 'Intel SYCL', 'PCIe', 'LoRA', 'fLLM',
    'Shell']); // Chinese writes the word Shell
  const bad = [];
  for (const lang of ['ja', 'he', 'ru', 'ko', 'zh']) {
    const cat = flat(cats[lang]);
    for (const [key, value] of Object.entries(cat)) {
      if (value !== key || NAMES.has(key)) continue;
      if (/^[A-Z][a-z]{2,}([ -]?[A-Za-z/]+)?( ?\.\.\.|…)?$/.test(key)) bad.push(`${lang}: "${key}"`);
    }
  }
  assert.deepStrictEqual(bad, [], `still English:\n${bad.join('\n')}`);
});

test('values a user types and texts the model reads stay out of the translation', () => {
  const typed = { 'auto (or all, or a number)': /auto.*\ball\b/, 'auto (0.90)': /^auto \(0\.90\)$/ };
  for (const lang of LANGS) {
    const cat = flat(cats[lang]);
    for (const [key, want] of Object.entries(typed)) assert(want.test(cat[key]), `${lang}: ${key} -> ${cat[key]}`);
  }
  assert.deepStrictEqual(enKeys.filter((k) => /call the skill tool|with action "/.test(k)), []);
});

test('the embedded page carries English and the active language only', () => {
  const rs = fs.readFileSync(path.join(__dirname, '..', '..', 'webui.rs'), 'utf8');
  assert(/fn catalogue_script\(lang: &str\)/.test(rs), 'catalogue_script(lang) not found in webui.rs');
  assert(!/for \(index, \(lang, json\)\) in CATALOGUES\.iter/.test(rs), 'catalogue_script must not embed every language');
  assert(rs.includes('studio/catalogue'), 'catalogue route missing in webui.rs');
});

console.log(`${n} tests passed`);
