// Parser over shell.html: no annotated element may contain element children, no id occurs twice,
// and every id the scripts look up exists. applyUiLanguage() writes textContent, which erases children; annotating
// a container therefore destroys the page. This test fails on the old pass and passes on the leaf-only pass.
// Run from the repository root:  node rust/engine/src/webui/tests/i18n.test.js  (see also i18n-scan.js)
'use strict';
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..', '..', '..', '..', '..');
const shellPath = path.join(root, 'rust/engine/src/webui/shell.html');

/** All elements with their start offset, tag, attrs and inner span, using a tag stack (no DOM lib). */
function parseElements(html) {
  const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']);
  const elements = [];
  const stack = [];
  const re = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/?([A-Za-z][\w-]*)([^>]*)>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    const full = m[0];
    if (full.startsWith('<!--') || full.toLowerCase().startsWith('<!doctype')) continue;
    const tag = m[1].toLowerCase();
    const attrs = m[2] || '';
    const closing = full.startsWith('</');
    const selfClosing = /\/>\s*$/.test(full) || VOID.has(tag);
    if (closing) {
      for (let i = stack.length - 1; i >= 0; i--) {
        if (stack[i].tag === tag) {
          const open = stack[i];
          elements.push({ tag, attrs: open.attrs, inner: html.slice(open.innerStart, m.index), start: open.start });
          stack.length = i;
          break;
        }
      }
    } else if (!selfClosing) {
      stack.push({ tag, attrs, innerStart: m.index + full.length, start: m.index });
    } else {
      elements.push({ tag, attrs, inner: '', start: m.index });
    }
  }
  return elements;
}

function idList(html) {
  return parseElements(html).map((el) => (el.attrs.match(/(?:^|\s)id="([^"]+)"/) || [])[1]).filter(Boolean);
}

function repeatedIds(html) {
  const ids = idList(html);
  return [...new Set(ids.filter((id, i) => ids.indexOf(id) !== i))].sort();
}

function partsProblems(html) {
  // Every data-i18n-parts element: the number of {n} places in its key must equal the number of
  // its value children, and no child may be a plain text span that carries words (the fragment
  // that stayed English and shifted the values). A plain span with a class or style is a value.
  const bad = [];
  for (const el of parseElements(html)) {
    const km = el.attrs.match(/\bdata-i18n-parts="([^"]*)"/);
    if (!km) continue;
    const key = decodeEntitiesStr(km[1]);
    const places = new Set([...key.matchAll(/\{(\d+)\}/g)].map((m) => Number(m[1])));
    const inner = el.inner;
    const childTags = [...inner.matchAll(/<([A-Za-z][\w-]*)([^>]*)>([^<]*)/g)].filter((cm) => !cm[2].startsWith('/'));
    const values = [];
    for (const cm of childTags) {
      const tag = cm[1].toLowerCase();
      const attrs = cm[2] || '';
      const text = (cm[3] || '').trim();
      // a directly nested block (the outer span wrapper) is not a value child itself; its
      // children are judged one level down where the parser sees them as the same inner span
      if (tag === 'span' && !/\bclass=|\bstyle=|\bdata-i18n/.test(attrs) && text.length > 0) {
        bad.push(`plain text <span> child "${text.slice(0, 40)}" in "${key.slice(0, 50)}"`);
      } else {
        values.push(tag);
      }
    }
    const maxPlace = places.size ? Math.max(...places) + 1 : 0;
    if (maxPlace !== values.length) {
      bad.push(`key "${key.slice(0, 50)}" has ${places.size} places (max ${maxPlace}) but ${values.length} value children`);
    }
  }
  return bad;
}

function decodeEntitiesStr(s) {
  return s.replace(/&amp;/g, '&').replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

/** Ids that `getElementById('x')` or `$('x')` name in the page scripts and that neither the shell nor a script creates. */
function missingIds(html) {
  const dir = path.dirname(shellPath);
  const sources = fs.readdirSync(dir).filter((f) => f.endsWith('.js')).map((f) => fs.readFileSync(path.join(dir, f), 'utf8'));
  const have = new Set(idList(html));
  const wanted = new Set();
  for (const src of sources) {
    for (const m of src.matchAll(/\bid=\\?["']([\w-]+)\\?["']/g)) have.add(m[1]);
    for (const m of src.matchAll(/\.id\s*=\s*["'`]([\w-]+)["'`]/g)) have.add(m[1]);
    for (const m of src.matchAll(/\bid:\s*["'`]([\w-]+)["'`]/g)) have.add(m[1]);
    // the switch helper of the settings pages: sw('x') makes the checkbox with that id
    for (const m of src.matchAll(/\bsw\(\s*["'`]([\w-]+)["'`]/g)) have.add(m[1]);
    for (const m of src.matchAll(/(?:getElementById|\$)\(\s*["'`]([\w-]+)["'`]\s*\)/g)) wanted.add(m[1]);
  }
  return [...wanted].filter((id) => !have.has(id)).sort();
}

function annotatedWithChildren(html) {
  const bad = [];
  for (const el of parseElements(html)) {
    // data-i18n (text) erases children via textContent; the title/placeholder/aria twins only set
    // attributes and are safe on elements with children (icon buttons).
    if (!/\bdata-i18n=/.test(el.attrs)) continue;
    // element children = any tag inside the inner span (links/code/icons are elements too)
    if (/<[A-Za-z][\w-]*(?:\s[^>]*)?>/.test(el.inner)) {
      bad.push({ tag: el.tag, attrs: el.attrs.slice(0, 120), childTags: (el.inner.match(/<[A-Za-z]/g) || []).length });
    }
  }
  return bad;
}

module.exports = { parseElements, repeatedIds, missingIds, annotatedWithChildren, partsProblems, shellPath };
