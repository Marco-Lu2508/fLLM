// Language of the interface: the catalogue lookup for the Studio.
// One catalogue file per language lives in webui/i18n/ (en is the source text and the fallback).
// Keys are the English strings the code passes to tr(); {0} {1} ... are the placeholders.
// A plural value is an object {one, other, few, many}; trPlural picks the form by the count.
// The native app reads the same files (desktop/native/src/i18n.rs), so both interfaces share one text.
'use strict';

const UI_LANGUAGES = [
  { value: 'en', label: 'English', native: 'English' },
  { value: 'de', label: 'Deutsch', native: 'Deutsch' },
  { value: 'fr', label: 'Français', native: 'Français' },
  { value: 'es', label: 'Español', native: 'Español' },
  { value: 'pt', label: 'Português', native: 'Português' },
  { value: 'ru', label: 'Русский', native: 'Русский' },
  { value: 'zh', label: '简体中文', native: '简体中文' },
  { value: 'ja', label: '日本語', native: '日本語' },
  { value: 'ko', label: '한국어', native: '한국어' },
  { value: 'he', label: 'עברית', native: 'עברית' },
];
const UI_LANGUAGE_KEYS = new Set(UI_LANGUAGES.map((l) => l.value));
const UI_LANGUAGES_BY_TAG = {
  'zh-cn': 'zh', 'zh-hans': 'zh', 'zh-tw': 'zh', 'zh-hk': 'zh', 'zh': 'zh',
  'ja-jp': 'ja', 'ja': 'ja', 'ko-kr': 'ko', 'ko': 'ko',
  'he-il': 'he', 'he': 'he', 'iw': 'he', 'pt-pt': 'pt', 'pt-br': 'pt',
  'ru-ru': 'ru', 'de-de': 'de', 'fr-fr': 'fr', 'es-es': 'es', 'en-us': 'en', 'en-gb': 'en',
};
function uiLanguageFromTag(tag) {
  if (!tag) return null;
  const t = String(tag).trim().toLowerCase().replace(/_/g, '-');
  if (UI_LANGUAGE_KEYS.has(t)) return t;
  if (UI_LANGUAGES_BY_TAG[t]) return UI_LANGUAGES_BY_TAG[t];
  const head = t.split('-')[0];
  return UI_LANGUAGE_KEYS.has(head) ? head : null;
}
function systemUiLanguage() {
  const pick = (tags) => {
    for (const t of tags || []) { const v = uiLanguageFromTag(t); if (v) return v; }
    return null;
  };
  return pick(navigator.languages) || pick([navigator.language]) || 'en';
}
const UI_LANG_STORAGE_KEY = 'fllm.studio.lang.v1';
function savedUiLanguage() {
  try {
    const v = localStorage.getItem(UI_LANG_STORAGE_KEY);
    return v && (UI_LANGUAGE_KEYS.has(v) || v === 'pseudo') ? v : null;
  } catch (_) { return null; }
}
function saveUiLanguage(v) {
  try { localStorage.setItem(UI_LANG_STORAGE_KEY, v); } catch (_) {}
  try { document.cookie = 'fllm_lang=' + v + '; path=/; max-age=31536000; samesite=lax'; } catch (_) {}
}
/** Loads a catalogue that the embedded page did not carry from its route. Resolves
 * false when the route is unreachable: the caller then keeps the English fallback, so an
 * offline page still works with exactly what was embedded. */
function uiLoadCatalogue(lang) {
  if (!uiCatalog || uiCatalog[lang]) return Promise.resolve(true);
  return fetch('/studio/catalogue/' + lang + '.json')
    .then((r) => (r.ok ? r.json() : null))
    .then((json) => { if (json) { uiCatalog[lang] = json; return true; } return false; })
    .catch(() => false);
}
/** At boot: a saved language the embedded page did not carry comes from its route now. */
function uiBootCatalogue() {
  if (uiLang === 'en' || uiLang === 'pseudo') return;
  uiLoadCatalogue(uiLang).then((ok) => { if (ok) applyUiLanguage(); });
}
let uiLang = savedUiLanguage() || systemUiLanguage();
let uiCatalog = null;      // { en: {...}, de: {...}, ... } as embedded by the server
let uiCatalogReady = false;

function uiLocaleTag() {
  return uiLang === 'zh' ? 'zh-CN' : uiLang === 'he' ? 'he-IL' : uiLang === 'pt' ? 'pt-BR' : uiLang === 'en' ? 'en-US' : uiLang;
}
function pluralCategory(n) {
  if (uiLang === 'ru') {
    const m10 = n % 10, m100 = n % 100;
    if (m10 === 1 && m100 !== 11) return 'one';
    if (m10 >= 2 && m10 <= 4 && (m100 < 12 || m100 > 14)) return 'few';
    if (m10 === 0 || (m10 >= 5 && m10 <= 9) || (m100 >= 11 && m100 <= 14)) return 'many';
    return 'other';
  }
  if (uiLang === 'he') {
    if (n === 1) return 'one';
    if (n === 2) return 'two';
    if (n > 10 && n % 10 === 0) return 'many';
    return 'other';
  }
  return n === 1 || n === -1 ? 'one' : 'other';
}
function fillPlaceholders(text, values) {
  if (!values) return text;
  return String(text).replace(/\{(\d+)\}/g, (_, i) => {
    const v = values[Number(i)];
    return v == null ? '' : String(v);
  });
}
/** The catalogue text for `key` (an English string), or the key itself when no catalogue is loaded. */
function tr(key, ...values) {
  if (uiLang === 'pseudo') {
    // Pseudo language: a key in the English catalogue reads ⟦key⟧. A key that is not in it
    // at all - a variable label the scan cannot see - reads ⟦?key⟧, and the pseudo proof
    // fails on it unless it is data, so it can never pass silently as plain English.
    const known = uiCatalog && uiCatalog.en && Object.prototype.hasOwnProperty.call(uiCatalog.en, key);
    const text = (known ? '⟦' : '⟦?') + key + '⟧';
    return fillPlaceholders(text, values.length ? values.flat(Infinity) : undefined);
  }
  const en = uiCatalog && uiCatalog.en ? uiCatalog.en[key] : undefined;
  const cat = uiCatalog && uiCatalog[uiLang] ? uiCatalog[uiLang][key] : undefined;
  let text = cat !== undefined ? cat : en !== undefined ? en : key;
  if (text && typeof text === 'object') text = text.other !== undefined ? text.other : text.one;
  return fillPlaceholders(text, values.length ? values.flat(Infinity) : undefined);
}
/** Plural form: `key` is a catalogue entry {one, other, few, many}; `n` is the count (also {0}). */
function trPlural(key, n, ...rest) {
  if (uiLang === 'pseudo') {
    const known = uiCatalog && uiCatalog.en && Object.prototype.hasOwnProperty.call(uiCatalog.en, key);
    const text = (known ? '⟦' : '⟦?') + key + '⟧';
    const vals = [uiFormatNumber(n), ...rest.flat(Infinity)];
    return fillPlaceholders(text, vals);
  }
  const en = uiCatalog && uiCatalog.en ? uiCatalog.en[key] : undefined;
  const cat = uiCatalog && uiCatalog[uiLang] ? uiCatalog[uiLang][key] : undefined;
  const entry = cat !== undefined ? cat : en;
  const catName = pluralCategory(Math.abs(n));
  let text;
  if (entry && typeof entry === 'object') {
    text = entry[catName] !== undefined ? entry[catName] : entry.other !== undefined ? entry.other : entry.one;
  } else if (typeof entry === 'string') text = entry;
  else text = key;
  const values = [uiFormatNumber(n), ...rest.flat(Infinity)];
  return fillPlaceholders(text, values);
}
function uiFormatNumber(n) {
  try { return new Intl.NumberFormat(uiLocaleTag()).format(n); }
  catch (_) { return String(n); }
}
function uiFormatBytes(bytes) {
  const b = Number(bytes || 0);
  if (b <= 0) return tr('0 B');
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(Math.floor(Math.log(b) / Math.log(1024)), units.length - 1);
  const v = b / Math.pow(1024, i);
  const num = new Intl.NumberFormat(uiLocaleTag(), { maximumFractionDigits: i === 0 ? 0 : 1 }).format(v);
  return `${num} ${units[i]}`;
}
function uiFormatDateTime(ts) {
  try { return new Date(ts).toLocaleString(uiLocaleTag()); }
  catch (_) { return new Date(ts).toLocaleString(); }
}
function uiFormatDate(ts) {
  try { return new Date(ts).toLocaleDateString(uiLocaleTag()); }
  catch (_) { return new Date(ts).toLocaleDateString(); }
}
function uiIsRtl() { return uiLang === 'he'; }
/** Apply the language now: dir/lang on the page, then every [data-i18n] node, then a re-draw hook. */
function applyUiLanguage() {
  const root = document.documentElement;
  root.lang = uiLocaleTag();
  root.dir = uiIsRtl() ? 'rtl' : 'ltr';
  root.classList.toggle('rtl', uiIsRtl());
  document.title = tr('fLLM Studio');
  document.querySelectorAll('[data-i18n-parts]').forEach((el) => {
    const key = el.getAttribute('data-i18n-parts');
    // Only children that are no plain text span count as values ({0}, {1}, ...). A span that
    // carries words is part of the sentence and comes from the translation; cloning it would
    // keep its English on a translated page and shift every value after it by one.
    const isValueChild = (n) => !(n.tagName === 'SPAN' && !n.className && !n.getAttribute('style') && !n.getAttribute('data-i18n') && n.textContent.trim().length > 0);
    const parts = [...el.children].filter(isValueChild);
    const tpl = tr(key);
    // split the translation at {0} {1} ... and re-insert the original children in order
    const re = /\{(\d+)\}/g;
    const nodes = [];
    let last = 0, m;
    while ((m = re.exec(tpl)) !== null) {
      if (m.index > last) nodes.push(document.createTextNode(tpl.slice(last, m.index)));
      const part = parts[Number(m[1])];
      if (part) nodes.push(part.cloneNode(true));
      last = m.index + m[0].length;
    }
    if (last < tpl.length) nodes.push(document.createTextNode(tpl.slice(last)));
    if (nodes.length) { el.replaceChildren(...nodes); }
  });
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    // A node with element children (an icon, a link) keeps its children: annotating it would erase
    // them. The leaf-only rule is enforced by tests/i18n-shellparse.js; here we skip and report.
    if (el.children.length > 0) { console.warn('[i18n] data-i18n on a non-leaf element, skipped:', el.tagName, el.getAttribute('data-i18n')); return; }
    el.textContent = tr(el.getAttribute('data-i18n'));
  });
  document.querySelectorAll('[data-i18n-title]').forEach((el) => { el.title = tr(el.getAttribute('data-i18n-title')); });
  document.querySelectorAll('[data-i18n-placeholder]').forEach((el) => { el.placeholder = tr(el.getAttribute('data-i18n-placeholder')); });
  document.querySelectorAll('[data-i18n-aria-label]').forEach((el) => { el.setAttribute('aria-label', tr(el.getAttribute('data-i18n-aria-label'))); });
  if (typeof window !== 'undefined' && typeof window.__fllmRedrawForLanguage === 'function') window.__fllmRedrawForLanguage();
  // The JS-built panes (engine.js, voice.js, ...) bake English into innerHTML once at boot;
  // a language switch must rebuild them, or the switch only changes the annotated shell.
  if (typeof window !== 'undefined' && typeof window.__fllmRebuildPanesForLanguage === 'function') window.__fllmRebuildPanesForLanguage();
}
function setUiLanguage(v, redraw) {
  // 'pseudo' is accepted for the point-4 window proof only: no picker or system path produces it,
  // and the catalogue it selects is injected by the test harness, never shipped.
  if (v === 'pseudo') { uiLang = v; applyUiLanguage(); return; }
  if (!UI_LANGUAGE_KEYS.has(v)) return;
  uiLang = v;
  saveUiLanguage(v);
  // A catalogue the embedded page did not carry comes from its route first; the
  // switch applies at once either way, with English fallback while it loads or if it fails.
  uiLoadCatalogue(v).then(() => applyUiLanguage());
}
/** The picker of the first start and of Settings: one <select> that applies at once. */
function uiLanguageSelect(id) {
  const sel = document.createElement('select');
  if (id) sel.id = id;
  sel.className = 'ui-lang-select';
  sel.setAttribute('aria-label', tr('Language'));
  for (const l of UI_LANGUAGES) {
    const opt = document.createElement('option');
    opt.value = l.value;
    opt.textContent = l.native;
    opt.selected = l.value === uiLang;
    sel.appendChild(opt);
  }
  sel.addEventListener('change', () => setUiLanguage(sel.value));
  return sel;
}
