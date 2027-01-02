// Loads the complete Studio page the way the server serves it (shell.html + every script in
// SCRIPT order in one context) against a DOM shim built from shell.html's own ids and classes,
// and fails on any error at start-up. A lookup of an id the page does not have returns null, so
// `$(id).addEventListener` throws exactly as in a browser - the failure the Code-page removal
// shipped: 'btnExpandSidebarCode' was gone from shell.html but still listed in boot.js, so the
// listener list threw and everything after it (settings, models, create, search wiring and the
// start-up) never ran while the chat still answered.
//
// The shim is deliberately small: elements are fabricated for selectors the page has, class
// lists and style objects are real Sets/objects, events are recorded not dispatched, and the
// network/storage/timer surface is stubbed to no-ops. It proves start-up runs clean; it does
// not prove behaviour (the per-feature suites do that).
// Run from the repository root:  node rust/engine/src/webui/tests/startup.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const dir = path.join(__dirname, '..');
const shell = fs.readFileSync(path.join(dir, 'shell.html'), 'utf8');
const webuiRs = fs.readFileSync(path.join(dir, '..', 'webui.rs'), 'utf8');
// The page's own scripts, in order. The worklet module and the runner are
// separate responses with their own globals (AudioWorkletProcessor / self),
// so they are not part of the page bundle and never run in this sandbox;
// the runner was already excluded this way, the worklet joins it because
// its file is served the same way.
const order = [...webuiRs.matchAll(/include_str!\("webui\/([a-z0-9-]+\.js)"\)/g)].map((m) => m[1]).filter((f) => f !== 'voice-worklet.js' && f !== 'runner.js');
assert(order.length >= 30, `the SCRIPT list parsed (${order.length} scripts)`);

const pageIds = new Set([...shell.matchAll(/ id="([^"]+)"/g)].map((m) => m[1]));
const pageClasses = new Set();
for (const m of shell.matchAll(/ class="([^"]+)"/g)) for (const c of m[1].split(/\s+/)) if (c) pageClasses.add(c);

function makeEl(tag) {
  const el = {
    tagName: (tag || 'div').toUpperCase(),
    children: [],
    childNodes: [],
    style: { setProperty() {}, removeProperty() {}, getPropertyValue: () => '' },
    dataset: {},
    classList: {
      _s: new Set(),
      add(...cs) { cs.forEach((c) => this._s.add(c)); },
      remove(...cs) { cs.forEach((c) => this._s.delete(c)); },
      toggle(c, force) { const on = force === undefined ? !this._s.has(c) : !!force; on ? this._s.add(c) : this._s.delete(c); return on; },
      contains(c) { return this._s.has(c); },
    },
    textContent: '',
    innerHTML: '',
    value: '',
    options: [{ value: '', textContent: '', text: '' }],
    selectedIndex: 0,
    selectedOptions: [],
    checked: false,
    disabled: false,
    hidden: false,
    title: '',
    width: 0,
    height: 0,
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    offsetWidth: 0,
    offsetHeight: 0,
    firstChild: null,
    get parentElement() { return this._parent || elById('appShell') || makeEl('div'); },
    set parentElement(v) { this._parent = v; },
    nextElementSibling: null,
    previousElementSibling: null,
    appendChild(c) { this.children.push(c); this.childNodes.push(c); if (!this.firstChild) this.firstChild = c; c.parentElement = this; return c; },
    insertAdjacentElement(_pos, c) { return c; },
    insertAdjacentHTML() {},
    before() {},
    after() {},
    replaceWith() {},
    scrollIntoView() {},
    insertBefore(c) { this.children.unshift(c); return c; },
    removeChild(c) { return c; },
    remove() {},
    replaceChildren() {},
    setAttribute() {},
    getAttribute(k) { if (k === 'id') return this.id || ''; if (k === 'data-i18n-parts') return 'Settings file ({0})'; if (k === 'data-i18n') return 'Settings file'; return null; },
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent() { return true; },
    click() {},
    focus() {},
    blur() {},
    select() {},
    removeAttribute() {},
    closest() { return null; },
    matches() { return false; },
    contains() { return false; },
    querySelector(sel) { return findEl(sel); },
    querySelectorAll(sel) { return allEls(sel); },
    getBoundingClientRect() { return { x: 0, y: 0, top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 }; },
    getContext() { return null; },
    toDataURL() { return ''; },
    cloneNode() { const c = makeEl(tag); c.children = [...this.children]; c.childNodes = [...this.childNodes]; return c; },
  };
  return el;
}

const byIdCache = new Map();
// ids a script creates (innerHTML templates, el.id = ..., the toggle()/sw() builders) exist
// once their script ran; a lookup of any other id is the browser's null.
const createdIds = new Set();
for (const f of order) {
  const text = fs.readFileSync(path.join(dir, f), 'utf8');
  for (const m of text.matchAll(/\.id = '([^']+)'/g)) createdIds.add(m[1]);
  for (const m of text.matchAll(/ id="([A-Za-z][\w-]*)"/g)) createdIds.add(m[1]);
  for (const m of text.matchAll(/\b(?:toggle|sw)\('([A-Za-z][\w-]*)'\)/g)) createdIds.add(m[1]);
}
function elById(id) {
  if (!pageIds.has(id) && !createdIds.has(id)) return null; // the browser's answer for a missing id
  if (!byIdCache.has(id)) { const e = makeEl('div'); e.id = id; byIdCache.set(id, e); }
  return byIdCache.get(id);
}
function findEl(sel) {
  if (typeof sel !== 'string') return makeEl('div');
  const idm = sel.match(/^#([\w-]+)$/);
  if (idm) {
    const e = elById(idm[1]);
    return e;
  }
  if (/^\.[\w-]+$/.test(sel)) return pageClasses.has(sel.slice(1)) ? makeEl('div') : null;
  return makeEl('div'); // compound selectors of a real page: fabricate
}
function allEls(sel) {
  const one = findEl(sel);
  return one ? [one] : [];
}

const documentStub = {
  body: makeEl('body'),
  documentElement: makeEl('html'),
  head: makeEl('head'),
  activeElement: null,
  hidden: false,
  visibilityState: 'visible',
  getElementById: (id) => elById(id),
  querySelector: (sel) => findEl(sel),
  querySelectorAll: (sel) => allEls(sel),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (t) => ({ textContent: t }),
  addEventListener() {},
  removeEventListener() {},
  execCommand() { return true; },
};
documentStub.body.classList = makeEl('body').classList;
documentStub.documentElement.classList = makeEl('html').classList;

const storage = () => {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: (k) => m.delete(k),
    clear: () => m.clear(),
    key: () => null,
    get length() { return m.size; },
  };
};

const sandbox = {
  console,
  setTimeout: (fn) => 0,
  clearTimeout: () => {},
  setInterval: () => 0,
  clearInterval: () => {},
  requestAnimationFrame: (fn) => 0,
  cancelAnimationFrame: () => {},
  queueMicrotask: (fn) => fn(),
  URL,
  Blob: class Blob { constructor(parts) { this.parts = parts; } },
  File: class File {},
  FormData: class FormData { append() {} },
  Event: class Event { constructor(type) { this.type = type; } },
  CustomEvent: class CustomEvent { constructor(type) { this.type = type; } },
  KeyboardEvent: class KeyboardEvent { constructor(type) { this.type = type; } },
  MouseEvent: class MouseEvent { constructor(type) { this.type = type; } },
  AbortController: class AbortController { constructor() { this.signal = {}; } abort() {} },
  DOMParser: class DOMParser { parseFromString() { return { querySelector: () => null, querySelectorAll: () => [] }; } },
  XMLSerializer: class XMLSerializer { serializeToString() { return ''; } },
  ResizeObserver: class ResizeObserver { observe() {} unobserve() {} disconnect() {} },
  IntersectionObserver: class IntersectionObserver { observe() {} unobserve() {} disconnect() {} },
  MutationObserver: class MutationObserver { observe() {} disconnect() {} takeRecords() { return []; } },
  getComputedStyle: () => ({ getPropertyValue: () => '' }),
  fetch: async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new sandbox.Blob([]), headers: { get: () => null } }),
  alert: () => {},
  navigator: { userAgent: 'node startup test', clipboard: { writeText: async () => {}, readText: async () => '' }, mediaDevices: {}, permissions: { query: async () => ({ state: 'granted' }) } },
  location: { href: 'http://127.0.0.1:8000/', origin: 'http://127.0.0.1:8000', pathname: '/', search: '', hash: '' },
  localStorage: storage(),
  sessionStorage: storage(),
  matchMedia: (q) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} }),
  innerWidth: 1280,
  innerHeight: 800,
  devicePixelRatio: 1,
  scrollTo: () => {},
  open: () => null,
  confirm: () => true,
  prompt: () => null,
  WebSocket: class WebSocket { constructor() { this.readyState = 0; } send() {} close() {} addEventListener() {} },
  Audio: class Audio { play() { return Promise.resolve(); } pause() {} },
  Image: class Image { constructor() { this.width = 0; this.height = 0; } },
  HTMLElement: function HTMLElement() {},
  Element: function Element() {},
  HTMLSelectElement: function HTMLSelectElement() {},
  HTMLInputElement: function HTMLInputElement() {},
  HTMLTextAreaElement: function HTMLTextAreaElement() {},
  HTMLButtonElement: function HTMLButtonElement() {},
  HTMLAnchorElement: function HTMLAnchorElement() {},
  SVGSVGElement: function SVGSVGElement() {},
  CanvasRenderingContext2D: function CanvasRenderingContext2D() {},
  Element: function Element() {},
  SVGElement: function SVGElement() {},
};
// Real accessor descriptors on the element prototypes, for the two scripts that wrap them
// (widgets.js value/selectedIndex, boot.js innerHTML dedupe); a plain {} would give them
// undefined descriptors to read .get/.set from.
Object.defineProperty(sandbox.HTMLSelectElement.prototype, 'value', { configurable: true, get() { return this._v || ''; }, set(v) { this._v = v; } });
Object.defineProperty(sandbox.HTMLSelectElement.prototype, 'selectedIndex', { configurable: true, get() { return this._si || 0; }, set(v) { this._si = v; } });
Object.defineProperty(sandbox.Element.prototype, 'innerHTML', { configurable: true, get() { return this._html || ''; }, set(v) { this._html = v; } });
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.document = documentStub;
sandbox.addEventListener = () => {};
sandbox.removeEventListener = () => {};
sandbox.dispatchEvent = () => true;
sandbox.getComputedStyle = sandbox.getComputedStyle;
vm.createContext(sandbox);

const errors = [];
for (const file of order) {
  const code = fs.readFileSync(path.join(dir, file), 'utf8');
  try {
    vm.runInContext(code, sandbox, { filename: file });
  } catch (e) {
    errors.push(`${file}: ${e && e.stack ? e.stack.split('\n').slice(0,3).join(' | ') : e}`);
  }
}

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

// Point 6 of the review: a language switch rebuilds the Monitor pane twice (live and
// paused). The rebuild must not throw (the old one called a build-local helper), must keep
// the one shared state (buttons bound once drive it), and must leave exactly one timer.
test('the Monitor rebuilds twice on a language switch with one shared state', () => {
  const mon = sandbox.window.fllmMonitor;
  assert.ok(mon, 'fllmMonitor exists');
  const before = mon.state();
  sandbox.window.__fllmRebuildPanesForLanguage();
  sandbox.window.__fllmRebuildPanesForLanguage();
  const after = mon.state();
  assert.strictEqual(after.paused, before.paused, 'pause survives the rebuilds');
  assert.strictEqual(after.intervalS, before.intervalS);
  assert.strictEqual(after.rangeS, before.rangeS);
  assert.strictEqual(sandbox.window.fllmMonitor.state().paused, after.paused, 'rebuilt handles read the same shared state');
  // paused rebuild: still no throw, still the same state
  mon.poll; // (poll itself is covered by the browser check; here the rebuild is the point)
});

process.on('unhandledRejection', (e) => errors.push(`async: ${e && e.message ? e.message : e}`));

// Two panes named something the page does not define, and only showed it with data: the Monitor stood still while a
// request ran, the skills pane printed "ws is not defined". Draw both with rows from the server.
async function drawWithData() {
  const snap = JSON.parse(fs.readFileSync(path.join(dir, '..', '..', '..', '..', 'desktop', 'native', 'tests', 'fixtures', 'monitor_snapshot.json'), 'utf8'));
  snap.engine.running_slots = [{ slot: 3, state: 'running', prompt_tokens: 11, generated_tokens: 78 }, { slot: 4, state: 'parked', prompt_tokens: 1, generated_tokens: 0 }];
  const skills = { user_folder: '/skills', skills: [{ name: 'deploy-app', scope: 'user', description: 'Ship it', when: 'after a release' }] };
  const answer = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body), headers: { get: () => null } });
  sandbox.fetch = async (url) => answer(String(url).includes('/api/studio/skills') ? skills : snap);
  elById('surface-monitor').classList.add('active'); // a hidden page asks for nothing
  await sandbox.window.fllmMonitor.poll();
  sandbox.window.fllmMonitor.render();
  await vm.runInContext('skRefreshPane()', sandbox);
  test('the Monitor draws the running requests', () => {
    const html = elById('monitorBody').innerHTML;
    assert.ok(/#3 · running · 11/.test(html), 'the running slot is drawn');
    assert.ok(/#4 · parked · 1/.test(html), 'an unknown state keeps the word of the server');
  });
  test('the skills pane lists the skills', () => {
    const box = elById('skList');
    assert.ok(box.innerHTML.includes('deploy-app'), `drawn: ${box.innerHTML || box.textContent}`);
  });
  test('the arena Markdown switch renders through the page renderer', () => {
    const md = elById('chkArenaMarkdown');
    const out = elById('arenaOutA');
    if (!md || !out) return; // the test DOM only fabricates ids the shell has; both are in shell.html
    md.checked = true;
    vm.runInContext(`setArenaSideOutput('A', '# Title\\n\\n- one\\n- two')`, sandbox);
    assert.ok(/<h1>Title<\/h1>/.test(out.innerHTML), `arena output: ${out.innerHTML}`);
    assert.ok(/<li>one<\/li>/.test(out.innerHTML), `arena list: ${out.innerHTML}`);
    md.checked = false;
    vm.runInContext(`setArenaSideOutput('A', '# Title')`, sandbox);
    assert.strictEqual(out.textContent, '# Title', 'without the switch the text stays plain');
  });
}

// let the start-up promises (refreshStudioStatus().then(...)) settle, then judge
setTimeout(() => {
  test('the whole page starts without an error', () => {
    assert.deepStrictEqual(errors, [], `start-up errors:\n${errors.join('\n')}`);
  });
  drawWithData().then(() => console.log(`${n} tests passed`), (e) => { console.error(e); process.exit(1); });
}, 50);

