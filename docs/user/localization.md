# Interface languages

The desktop app and the web Studio speak ten languages: English, German,
French, Spanish, Portuguese, Russian, Chinese (simplified), Japanese,
Korean and Hebrew. The first start follows the language of your system
and offers a picker before anything is downloaded; Settings (Appearance)
changes it at once, with no restart. The model is never told: system
prompts, tool descriptions and API answers stay as they are. Only what
the window and the page draw goes through the catalogue.

## How it works

One catalogue file per language lives in `rust/engine/src/webui/i18n/`
(`en.json` is the source text and the fallback). A key is the English
string the code passes to the lookup; `{0}` `{1}` are placeholders; a
plural value is an object (`one`/`other`, plus `few`/`many` for Russian
and `two`/`many` for Hebrew). The native app reads the same files
(`desktop/native/src/i18n.rs`), so both interfaces share one text.

Tests prove it: `node rust/engine/src/webui/tests/i18n.test.js` and the
native `i18n` tests check that no key is missing, unused, differently
placeholdered or empty. A source scan
(`rust/engine/src/webui/tests/i18n-scan.js`) checks the other way round:
every literal of two or more English words in the web scripts must be an
argument of the lookup (`tr()`/`trPlural()`, or of a display helper whose
own body passes its argument to the lookup), wherever it stands, in a
variable, a ternary, an object field, a glued string or a template hole.
The arguments of the dialogs, toasts, `say()` and the text, title,
placeholder and aria-label sinks need the lookup in the expression
itself. What is not interface text is excused by name only: the file and
the exact object or function whose literals the model reads (system
prompts, tool descriptions and results), tables whose texts a named
display line looks up (the scan checks that the line stands there), and
ids that hold document data or program output. The broken
`title="" + tr(...)` attribute form is red as well. A browser walk
(`scripts/studio-language-check.py`) opens the dialogs, forms and
failures in English and in the chosen languages and fails on any text
that stayed English; a step whose element is missing is an error. A
switch of the interface language redraws everything that was drawn
before the catalogue arrived, including cards built at start-up.

German is written informally ("du"). The other languages were
translated with the same care, but native speakers have not checked
them; where a translation is wrong, the English text is the fallback
and corrections are welcome.

## Fonts and right-to-left

Hebrew glyphs ship with the app (Noto Sans Hebrew, SIL Open Font
License 1.1, 112 KB). Chinese, Japanese and Korean glyphs come from the
system fonts; the full faces are 9 to 18 MB each, so they are not
bundled. On a system without them the picker says so in that language
(`font.missing`) instead of showing boxes silently. The web Studio sets
`dir=rtl` for Hebrew; in the native app, iced draws Hebrew text with
the bundled face, but the window layout stays left-to-right (the
toolkit has no mirrored layout).

Numbers, dates, sizes and durations follow the chosen language
(`uiFormatNumber`, `uiFormatBytes` in the Studio; `format_number`,
`format_bytes` in the app).

## Settings

- Native app: Settings > Appearance > Language (`prefs.ui_lang`; empty
  follows the system; `FLLM_UI_LANG` overrides for one run).
- Studio: Settings > Appearance (stored in `fllm.studio.lang.v1`;
  the system language is the default on a first visit that has no
  saved choice).

The installer's first-start page calls `App::first_start_window`
(`desktop/native/src/app.rs`); the choice goes to `Message::LookLang`,
which applies it at once and closes the layer. Nothing downloads while
the picker is open.
