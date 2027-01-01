// Tests for the text preparation of reading aloud (Markdown removed, code skipped, long text chunked).
// Run from the repository root:  node rust/engine/src/webui/tests/voice.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const src = fs.readFileSync(path.join(__dirname, '..', 'voice.js'), 'utf8');
const begin = src.indexOf('// @pure-begin');
const end = src.indexOf('// @pure-end');
assert(begin >= 0 && end > begin, 'pure block markers not found in voice.js');
const V = new Function(`${src.slice(begin, end)}
return { stripForSpeech, chunkForSpeech, liveEventActions, dictationCut, pieceHasSpeech, liveSendBlock, newSpeechBuffer, speechArrive, speechNeedMs, speechReady, speechUnderrun, speechPlayed, dictationGate, dictationNoise, joinDictated, isNoSpeech };`)();

let n = 0;
const test = (name, fn) => { fn(); n++; console.log(`ok - ${name}`); };

test('code blocks are dropped, inline code keeps its words', () => {
  const t = V.stripForSpeech('Run this:\n```bash\nrm -rf /\necho hi\n```\nThen call `foo()` again.');
  assert.strictEqual(t, 'Run this:\nThen call foo() again.');
});

test('an unfinished code block is dropped to the end', () => {
  assert.strictEqual(V.stripForSpeech('Before\n```js\nlet a = 1;'), 'Before');
});

test('headings, lists, quotes and emphasis lose their marks', () => {
  const t = V.stripForSpeech('# Title\n\n- **bold** item\n- *it* and _that_\n1. first\n> quoted ~~old~~');
  assert.strictEqual(t, 'Title\nbold item\nit and that\nfirst\nquoted old');
});

test('snake_case words stay as they are', () => {
  assert.strictEqual(V.stripForSpeech('use my_var_name here'), 'use my_var_name here');
});

test('links and images give their text, bare addresses are dropped', () => {
  assert.strictEqual(V.stripForSpeech('See [the docs](https://x.org/a) and ![a cat](c.png) or https://x.org/b now'), 'See the docs and a cat or now');
});

test('tables are read as words without pipes and separator rows', () => {
  assert.strictEqual(V.stripForSpeech('| a | b |\n|---|:--:|\n| 1 | 2 |'), 'a b\n1 2');
});

test('html tags and think blocks are removed', () => {
  assert.strictEqual(V.stripForSpeech('<think>secret plan</think>Hello <b>you</b>'), 'Hello you');
});

test('nothing but code gives an empty text', () => {
  assert.strictEqual(V.stripForSpeech('```\ncode\n```'), '');
  assert.deepStrictEqual(V.chunkForSpeech(''), []);
});

test('chunkForSpeech cuts at sentence ends and respects the limit', () => {
  const text = 'One two three. Four five six. Seven eight nine.';
  assert.deepStrictEqual(V.chunkForSpeech(text, 32), ['One two three. Four five six.', 'Seven eight nine.']);
  assert.deepStrictEqual(V.chunkForSpeech(text, 200), [text]);
});

test('a very long sentence is cut at commas or spaces, nothing is lost', () => {
  const sentence = `${'word, '.repeat(100)}end.`;
  const parts = V.chunkForSpeech(sentence, 50);
  assert(parts.every((p) => p.length <= 50), parts.map((p) => p.length).join());
  assert.strictEqual(parts.join(' ').replace(/\s+/g, ' '), sentence.replace(/\s+/g, ' '));
  assert.strictEqual(V.chunkForSpeech('x'.repeat(130), 50).join(''), 'x'.repeat(130));
});

test('lines stay apart', () => {
  assert.deepStrictEqual(V.chunkForSpeech('First line\nSecond line', 200), ['First line', 'Second line']);
});

// ---- the live conversation over /v1/realtime ----
// These run the page's own event translation (`liveEventActions`, the
// pure core of `handleLiveEvent`) against the wire shapes the server
// actually sends (the recorded realtime fixtures): sound rides in
// `delta`, one answer makes one turn, a permanent refusal is fatal.
test('the delta field of the realtime audio events is what gets played', () => {
  const st = { muted: false };
  const actions = V.liveEventActions({ type: 'response.output_audio.delta', delta: 'AAECAw==' }, st);
  assert.deepStrictEqual(actions, [
    { do: 'play', b64: 'AAECAw==' },
    { do: 'state', text: 'Speaking…' },
  ]);
  // no delta, no sound: nothing plays
  assert.deepStrictEqual(V.liveEventActions({ type: 'response.output_audio.delta' }, st), []);
});

test('one answer makes one turn however many done events arrive', () => {
  const st = { muted: false, userFinal: 'Hallo?', userLive: '', assistantLive: 'Gut. ' };
  const turns = [];
  for (const ty of ['response.output_text.done', 'response.output_audio_transcript.done', 'response.output_audio.done']) {
    for (const a of V.liveEventActions({ type: ty, text: 'Gut.', transcript: 'Gut.' }, st)) {
      if (a.do === 'turn') turns.push(a);
    }
  }
  assert.strictEqual(turns.length, 1, JSON.stringify(turns));
  assert.strictEqual(turns[0].user, 'Hallo?');
  assert.strictEqual(turns[0].reply, 'Gut.');
  assert.strictEqual(st.assistantLive, '');
});

test('a permanent refusal is fatal, a transient error only toasts', () => {
  const st = { muted: false };
  const fatal = V.liveEventActions({ type: 'error', message: '401 Unauthorized: invalid API key' }, st);
  assert.deepStrictEqual(fatal, [{ do: 'fatal', message: '401 Unauthorized: invalid API key' }]);
  const nested = V.liveEventActions({ type: 'error', error: { message: 'no speech recogniser is configured', code: 'x' } }, st);
  assert.strictEqual(nested[0].do, 'fatal');
  const soft = V.liveEventActions({ type: 'error', message: 'the recogniser hiccuped' }, st);
  assert.strictEqual(soft[0].do, 'toast');
});

test('an interrupted answer keeps the question and what was said of it', () => {
  const st = { muted: false, userFinal: 'Wie wird das Wetter?', userLive: '', assistantLive: 'Morgen scheint ' };
  const actions = V.liveEventActions({ type: 'response.done', response: { status: 'cancelled' } }, st);
  assert.deepStrictEqual(actions, [{ do: 'turn', user: 'Wie wird das Wetter?', reply: 'Morgen scheint' }, { do: 'drain' }]);
  // a finished answer made its turn at its own done event
  assert.deepStrictEqual(V.liveEventActions({ type: 'response.done' }, st), [{ do: 'drain' }]);
});

test('a piece without speech is no error, every other refusal is one', () => {
  assert.strictEqual(V.isNoSpeech(400, 'the audio file contains no speech (empty sound)'), true);
  assert.strictEqual(V.isNoSpeech(400, 'unsupported audio format'), false);
  assert.strictEqual(V.isNoSpeech(500, 'contains no speech'), false);
});

test('the cleared event stops the scheduled sources (barge-in)', () => {
  const st = { muted: false };
  const actions = V.liveEventActions({ type: 'output_audio_buffer.cleared' }, st);
  assert(actions.some((a) => a.do === 'stopSources'), JSON.stringify(actions));
});

test('silence after speech is sent until speech_stopped, silence before is bounded', () => {
  const st = { heardSpeech: false, preRoll: 0 };
  // 2 s of quiet before speech: only the 0.5 s pre-roll goes out
  let sent = 0;
  for (let i = 0; i < 40; i++) if (V.liveSendBlock(st, 0, 1200)) sent += 1200;
  assert.strictEqual(sent, 12000, `pre-roll sent ${sent}`);
  // speech arrives
  assert.strictEqual(V.liveSendBlock(st, 0.2, 1200), true);
  // 90 s of quiet after: every block is sent (the server sees its 500 ms)
  let sentAfter = 0;
  for (let i = 0; i < 1800; i++) if (V.liveSendBlock(st, 0, 1200)) sentAfter += 1200;
  assert.strictEqual(sentAfter, 1800 * 1200);
});

test('dictation: one cut, every sample in exactly one piece (the double words)', () => {
  const rate = 16000;
  const samples = new Array(rate * 5).fill(0.5); // 3 s speech, then silence to 5 s
  samples.fill(0, rate * 3);
  const quietSince = rate * 3;
  const cut = V.dictationCut(samples, quietSince, rate);
  assert(cut, 'a cut after 1.4 s of quiet');
  // piece + rest cover every sample exactly once: no overlap, no gap
  assert.strictEqual(cut.piece.length + cut.rest.length, samples.length, 'piece and rest tile the input');
  assert.deepStrictEqual(cut.piece, samples.slice(0, cut.cut));
  assert.deepStrictEqual(cut.rest, samples.slice(cut.cut));
  assert.strictEqual(cut.cut, quietSince + Math.floor((samples.length - quietSince) / 2), 'middle of the silence');
  // the double-send shape: a piece sent at 1.45 s must not reappear
  // in the rest (the rest starts exactly at the cut)
  const again = V.dictationCut(samples.slice(0, Math.floor(rate * 1.45)), Math.floor(rate * 1.0), rate);
  assert.strictEqual(again, null, '0.45 s of quiet is not a cut at all');
});

test('dictation: a thinking pause of 1.0 s does not cut, 1.4 s does', () => {
  const rate = 16000;
  const samples = new Array(rate * 3).fill(0.5);
  samples.fill(0, rate * 2);
  const quietSince = rate * 2;
  assert.strictEqual(V.dictationCut(samples, quietSince + rate - Math.floor(rate * 1.0), rate), null, '1.0 s of quiet: keep going');
  assert.strictEqual(V.dictationCut(samples, quietSince, rate), null, 'the array ends 1.0 s after the quiet run began: still keep going');
  assert.strictEqual(V.dictationCut(samples, null, rate), null);
});

test('dictation: the gate follows this microphone noise, not a fixed level', () => {
  // a quiet room: gate at the 0.01 floor
  assert.strictEqual(V.dictationGate(0), 0.01);
  assert.strictEqual(V.dictationGate(0.001), 0.01);
  // a loud room (noise peak 0.08): gate 0.4 capped at 0.2
  assert.strictEqual(V.dictationGate(0.08), 0.2);
  // soft speech above a quiet room (0.02) counts; mush at 0.005 does not
  assert.strictEqual(V.pieceHasSpeech([0.02, 0], V.dictationGate(0.001)), true);
  assert.strictEqual(V.pieceHasSpeech([0.005, 0], V.dictationGate(0.001)), false);
  // the noise estimate moves toward quiet blocks and stays put on speech blocks
  const n1 = V.dictationNoise(0.01, 0.02);
  assert(n1 > 0.01 && n1 < 0.02, `noise moved: ${n1}`);
});

test('dictation: pieces join without the full stop the recogniser adds', () => {
  assert.strictEqual(V.joinDictated('', 'Hello world.'), 'Hello world.');
  // a continuation: previous text has no sentence end, the piece starts
  // with the recogniser full stop -> dropped, one space joins
  assert.strictEqual(
    V.joinDictated('to the opposite shore of', '. Kowloon you drive.'),
    'to the opposite shore of Kowloon you drive.');
  // a new sentence after a full stop keeps its stop
  assert.strictEqual(
    V.joinDictated('Leave the island.', 'Then drive.'),
    'Leave the island. Then drive.');
  assert.strictEqual(V.joinDictated('Text ', 'more'), 'Text more');
});

test('a piece without speech is never sent', () => {
  assert.strictEqual(V.pieceHasSpeech(new Array(16000).fill(0)), false);
  assert.strictEqual(V.pieceHasSpeech(new Array(16000).fill(0.01)), false);
  const s = new Array(16000).fill(0); s[8000] = 0.2;
  assert.strictEqual(V.pieceHasSpeech(s), true);
});

test('reading aloud: at 0.27x production nothing starts before the buffer covers the sentence, then every sample plays with no gap', () => {
  // The page scheduling model, driven the way speakWithServer drives
  // it: pieces of 80 ms arrive at 0.27 seconds of sound per second of
  // time (the measured production of the slow machine), the text is
  // 138 characters (about 8.6 s of speech), the play head starts at 0.
  const totalMs = 8640, pieceMs = 80, rate = 0.27, chars = 138;
  const arrivals = [];
  for (let at = 0; at < totalMs; at += pieceMs) arrivals.push(at / rate);
  // the caller: arrive, then flush when ready; a flush schedules the
  // whole buffer back to back from the play head (clamped to now)
  const st = V.newSpeechBuffer();
  let playHead = 0, buffered = 0, firstStart = null, gaps = 0, played = 0;
  for (let i = 0; i < arrivals.length; i++) {
    const now = arrivals[i];
    V.speechArrive(st, pieceMs, now); buffered += pieceMs;
    if (st.started && playHead < now) { V.speechUnderrun(st); buffered = st.bufferedMs; }
    const need = V.speechNeedMs(st, chars);
    const atEnd = i === arrivals.length - 1;
    if (V.speechReady(st, need, atEnd)) {
      const start = Math.max(playHead, now);
      if (firstStart === null) firstStart = now;
      else if (start > playHead + 0.5) gaps += 1;
      playHead = start + buffered; played += buffered;
      V.speechPlayed(st, buffered); buffered = st.bufferedMs;
    }
    if (atEnd) assert.strictEqual(buffered, 0, 'the end flushes the rest');
  }
  assert.strictEqual(played, totalMs, 'all samples played');
  assert.strictEqual(gaps, 0, `no gap after the start (first sound at ${Math.round(firstStart)} ms)`);
  assert(firstStart >= 1500, `the first sound waits for the buffer (started at ${Math.round(firstStart)} ms)`);
  assert(st.rate > 0.2 && st.rate <= 0.3, `the production rate was measured: ${st.rate.toFixed(3)}`);
});

test('reading aloud: at 2x production the first sound also waits for its buffer, and nothing is lost', () => {
  const totalMs = 8640, pieceMs = 80, rate = 2, chars = 138;
  const arrivals = [];
  for (let at = 0; at < totalMs; at += pieceMs) arrivals.push(at / rate);
  const st = V.newSpeechBuffer();
  let playHead = 0, buffered = 0, firstStart = null, gaps = 0, played = 0;
  for (let i = 0; i < arrivals.length; i++) {
    const now = arrivals[i];
    V.speechArrive(st, pieceMs, now); buffered += pieceMs;
    if (st.started && playHead < now) { V.speechUnderrun(st); buffered = st.bufferedMs; }
    const need = V.speechNeedMs(st, chars);
    const atEnd = i === arrivals.length - 1;
    if (V.speechReady(st, need, atEnd)) {
      const start = Math.max(playHead, now);
      if (firstStart === null) firstStart = now;
      else if (start > playHead + 0.5) gaps += 1;
      playHead = start + buffered; played += buffered;
      V.speechPlayed(st, buffered); buffered = st.bufferedMs;
    }
  }
  assert.strictEqual(played, totalMs, 'all samples played');
  assert.strictEqual(gaps, 0, `no gap after the start (first sound at ${Math.round(firstStart)} ms)`);
  assert(firstStart >= 1000, `the first sound waits for the buffer even when production is fast (${Math.round(firstStart)} ms)`);
});

test('reading aloud: an underrun collects again instead of playing the next scrap', () => {
  const st = V.newSpeechBuffer();
  for (let i = 0; i < 40; i++) V.speechArrive(st, 80, i * 40); // 3.2 s buffered fast
  V.speechPlayed(st, st.bufferedMs);
  assert.strictEqual(st.started, true);
  // the play head passes every scheduled source while the stream is open
  V.speechUnderrun(st);
  assert.strictEqual(st.started, false);
  // one more scrap is held, not started
  V.speechArrive(st, 80, 5000);
  assert.strictEqual(V.speechReady(st, V.speechNeedMs(st, 138), false), false, 'a scrap after an underrun is held');
  // null is never a start time: ready is a boolean, the caller schedules a number
  assert.strictEqual(typeof V.speechReady(st, 1500, true), 'boolean');
});

test('reading aloud: the old null arithmetic would have held nothing (the caller uses booleans)', () => {
  // Regression shape of the earlier defect: `null / 1000` is 0 in
  // JavaScript, so a hold decision became "start at 0". The scheduler
  // now answers with booleans only; assert the type at every step.
  const st = V.newSpeechBuffer();
  for (let i = 0; i < 20; i++) {
    V.speechArrive(st, 80, i * 300);
    assert.strictEqual(typeof V.speechReady(st, V.speechNeedMs(st, 200), false), 'boolean');
  }
});

test('a voice load waits only for its own download, not an older finished one', () => {
  // The poll line runs against a downloads list whose only 'done'
  // entry is an older download: the load must not count it.
  const line = src.match(/const mine = downloadId \?[^;]+;/);
  assert(line, 'the own-download poll line found in voice.js');
  const downloads = [{ id: 'old-1', state: 'done' }, { id: 'mine-2', state: 'running' }];
  const mine = new Function('prog', 'downloadId', line[0] + '\nreturn mine;')({ downloads }, 'mine-2');
  assert(mine && mine.id === 'mine-2' && mine.state !== 'done', 'only the own download decides');
  const none = new Function('prog', 'downloadId', line[0] + '\nreturn mine;')({ downloads }, 'gone');
  assert.strictEqual(none, undefined, 'an absent own download is not done');
  assert(!line[0].includes("state === 'done'"), 'no any-done fallback remains');
});

test('onceOn replaces the handler on rebuild (the newest build runs)', () => {
  const m = src.match(/function onceOn\(el, key, type, fn\) \{[\s\S]*?\n      \}/);
  assert(m, 'onceOn found');
  const onceHandlers = new WeakMap();
  const onceOn = new Function('onceHandlers', m[0] + '\nreturn onceOn;')(onceHandlers);
  class El { constructor() { this.l = {}; } addEventListener(t, f) { (this.l[t] = this.l[t] || []).push(f); } removeEventListener(t, f) { this.l[t] = (this.l[t] || []).filter((x) => x !== f); } click() { (this.l.click || []).forEach((f) => f()); } }
  const el = new El();
  const calls = [];
  onceOn(el, 'stopSpeaking', 'click', () => calls.push('build1'));
  onceOn(el, 'stopSpeaking', 'click', () => calls.push('build2'));
  el.click();
  assert.deepStrictEqual(calls, ['build2']);
  assert.strictEqual(el.l.click.length, 1, 'exactly one handler');
});


test('tour: the hardware-error sentence is interpolated, not shown as source', () => {
  const m = src.match(/if \(state\.hardwareError\) return `([^`]*)`;/);
  assert(m, 'hardwareError branch found');
  assert(!m[1].includes("' + tr("), 'no concatenation left inside the template: ' + m[1]);
  assert(m[1].includes("${tr('You can still pick a model on the Models page.')}"), 'the sentence is interpolated through tr()');
  // and running it gives the sentence, never the source text
  const tr = (k) => 'DE:' + k;
  const escapeHtml = (s) => s;
  const describeComputer = () => 'BOX';
  const out = new Function('tr', 'escapeHtml', 'describeComputer', 'return `' + m[1] + '`;')(tr, escapeHtml, describeComputer);
  assert.strictEqual(out, '<p class="tour-box">BOX</p><p>DE:You can still pick a model on the Models page.</p>');
});

test('tour: the step titles go through tr() where they are shown', () => {
  assert(src.includes("$('tourTitle').textContent = tr(STEPS[tour.step]);"), 'tourTitle is set through tr()');
  const steps = ['Welcome to fLLM', 'Your computer', 'Pick a model', 'Three tips'];
  const de = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'i18n', 'de.json'), 'utf8'));
  for (const k of steps) assert(k in de, `catalogue key missing (de): ${k}`);
  assert(!/Sie/.test(de['Pick a model']), 'German tour titles use du, not Sie: ' + de['Pick a model']);
});

console.log(`${n} tests passed`);
