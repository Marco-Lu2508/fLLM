    // ==========================================================================
    // Everyday features: dictation (microphone), reading aloud, notifications when a long answer is done,
    // the welcome tour, and the hook for the quick-entry hotkey of the desktop app.
    // The keyboard shortcuts live in boot.js. Nothing here sends audio or text anywhere: the browser does the speech work.
    // ==========================================================================
    function build_voiceAndAlerts() {
      // @pure-begin
      /** Turns Markdown into plain text that sounds right when read aloud: no code, no marks, no web addresses. */
      function stripForSpeech(markdown) {
        let s = String(markdown || '');
        s = s.replace(/<think>[\s\S]*?(<\/think>|$)/gi, ' ');
        let fence = '';
        s = s.split('\n').filter((line) => { // fenced code blocks (an unfinished one runs to the end)
          const m = /^[ \t]*(```|~~~)/.exec(line);
          if (fence) { if (m && m[1] === fence) fence = ''; return false; }
          if (m) { fence = m[1]; return false; }
          return true;
        }).join('\n');
        s = s.replace(/<[^>\n]+>/g, ' ');
        s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1');
        s = s.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1');
        s = s.replace(/\bhttps?:\/\/[^\s)]+/g, ' ');
        s = s.replace(/`+([^`\n]*)`+/g, '$1');
        s = s.replace(/^[ \t]{0,3}#{1,6}[ \t]+/gm, '');
        s = s.replace(/^[ \t]{0,3}>[ \t]?/gm, '');
        s = s.replace(/^[ \t]*([-*+]|\d+[.)])[ \t]+/gm, '');
        s = s.replace(/^[ \t]*([-*_][ \t]*){3,}$/gm, '');
        s = s.replace(/^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*$/gm, ''); // table separator rows
        s = s.replace(/\|/g, ' ');
        s = s.replace(/(\*\*|__)(.+?)\1/g, '$2');
        s = s.replace(/(^|[\s(])[*_]([^*_\n]+?)[*_](?=[\s).,!?;:]|$)/g, '$1$2');
        s = s.replace(/~~/g, '').replace(/\*+/g, '');
        return s.split('\n').map((l) => l.replace(/[ \t]+/g, ' ').trim()).filter(Boolean).join('\n');
      }
      /** Cuts plain text into pieces of at most `max` characters at sentence ends (long sentences at commas or spaces). */
      function chunkForSpeech(text, max) {
        const limit = max || 220;
        const out = [];
        let cur = '';
        const flush = () => { if (cur.trim()) out.push(cur.trim()); cur = ''; };
        const sentences = [];
        for (const line of String(text || '').split('\n')) {
          const parts = line.match(/[^.!?]+[.!?]+["')\]]*\s*|[^.!?]+$/g) || [];
          for (const p of parts) sentences.push(p);
          sentences.push('\n');
        }
        for (let s of sentences) {
          if (s === '\n') { flush(); continue; }
          while (s.length > limit) {
            let cut = s.lastIndexOf(',', limit);
            if (cut < limit / 3) cut = s.lastIndexOf(' ', limit);
            if (cut < 1) cut = limit;
            if (cur) flush();
            out.push(s.slice(0, cut + 1).trim());
            s = s.slice(cut + 1);
          }
          if (cur.length + s.length > limit) flush();
          cur += s;
        }
        flush();
        return out.filter(Boolean);
      }
      /** The pure decision core of the live event handler:
          what one server event means, without touching the page. It
          returns actions for the handler to run: play this sound,
          stop the sources, make one turn, end the session, or toast
          this. The wire shapes are the server's own fixtures:
          sound rides in `delta` of response.output_audio.delta;
          audio.error carries `message` at the top. */
      function liveEventActions(data, state) {
        const ty = (data && data.type) || '';
        const actions = [];
        if (ty === 'input_audio_buffer.speech_started') actions.push({ do: 'state', text: 'Listening…' });
        else if (ty === 'input_audio_buffer.speech_stopped' || ty === 'input_audio_buffer.committed') actions.push({ do: 'state', text: 'Thinking…' });
        else if (ty === 'conversation.item.input_audio_transcription.delta') {
          state.userLive = (state.userLive || '') + (data.delta || '');
          actions.push({ do: 'userLive' });
        } else if (ty === 'conversation.item.input_audio_transcription.completed') {
          state.userFinal = data.transcript || '';
          actions.push({ do: 'userClear' });
        } else if (ty === 'response.output_text.delta' || ty === 'response.output_audio_transcript.delta') {
          state.assistantLive = (state.assistantLive || '') + (data.delta || '');
        } else if (ty === 'response.output_audio.delta' && (data.delta || data.audio)) {
          actions.push({ do: 'play', b64: data.delta || data.audio });
          if (!state.muted) actions.push({ do: 'state', text: 'Speaking…' });
        } else if (ty === 'output_audio_buffer.cleared') {
          actions.push({ do: 'stopSources' });
          if (!state.muted) actions.push({ do: 'state', text: 'Listening…' });
        } else if (ty === 'response.output_text.done' || ty === 'response.output_audio_transcript.done') {
          // One turn per answer: both done events arrive for
          // one answer; the first makes the turn and clears the buffers,
          // the second finds them empty and makes nothing.
          if (state.assistantLive || state.userLive || state.userFinal) {
            const reply = data.text || data.transcript || state.assistantLive || '';
            const user = state.userFinal || state.userLive || '';
            if (reply.trim() || user) actions.push({ do: 'turn', user, reply });
            state.userLive = ''; state.userFinal = ''; state.assistantLive = '';
          }
        } else if (ty === 'response.created') { if (!state.muted) actions.push({ do: 'state', text: 'Thinking…' }); }
        else if (ty === 'response.done') {
          // An interrupted answer has no done event for its text: the
          // question and what was said of the answer still make a turn.
          if (state.userFinal || state.assistantLive) {
            actions.push({ do: 'turn', user: state.userFinal || '', reply: (state.assistantLive || '').trim() });
            state.userFinal = ''; state.assistantLive = '';
          }
          actions.push({ do: 'drain' });
        } else if (ty === 'error') {
          // audio.error carries `message` at the top; error events carry
          // error.message. Read both. A permanent refusal
          // ends the session: the handler sets the flag the
          // close path reads.
          const msg = data.message || (data.error && data.error.message) || '';
          const permanent = /401|403|404|api key|valid api key|no (recogn|speech)|missing|not loaded|unavailable/i.test(msg) || (data.error && data.error.code && /401|403|404/.test(String(data.error.code)));
          if (permanent) actions.push({ do: 'fatal', message: msg });
          else actions.push({ do: 'toast', message: msg }, { do: 'state', text: 'Listening…' });
        }
        return actions;
      }

      /** Dictation segmentation: one cut, every sample in exactly one
          piece. `samples` is the accumulated dictation sound at
          16 kHz; `quietSince` is the sample count where the current
          quiet run began (or null). Returns the piece to send now and
          the samples that stay buffered, or null while speech is still
          running or the silence is shorter than `silenceMs`
          (1.4 s by default: a thinking pause is not the end of a
          sentence). The cut sits in the middle of the quiet run, so a
          word that ends soft is not halved; the samples before the
          cut go to the recogniser, the ones after stay for the next
          piece unsent. */
      function dictationCut(samples, quietSince, rate, silenceMs) {
        if (quietSince === null || quietSince === undefined) return null;
        const quietMs = (samples.length - quietSince) * 1000 / (rate || 16000);
        if (quietMs < (silenceMs || 1400)) return null;
        const cut = quietSince + Math.floor((samples.length - quietSince) / 2);
        return { piece: samples.slice(0, cut), rest: samples.slice(cut), cut };
      }
      /** Speech level gate relative to this microphone's own noise:
          the level below which a block counts as quiet. `noise` is the
          running noise estimate (updated by `feedDictation` from
          quiet blocks); the gate is at least 0.01 (a silent line) and
          at most 0.2, and five times the noise. A fixed 0.03 level
          misses soft speakers and hears a loud room as speech. */
      function dictationGate(noise) {
        const n = Math.max(0, noise || 0);
        return Math.min(0.2, Math.max(0.01, 5 * n));
      }
      /** Updates the noise estimate from one block: slowly toward the
          block's level while no speech was heard, so the gate in
          `dictationGate` follows this room and this microphone. */
      function dictationNoise(noise, peak) {
        if (!noise) return peak;
        return noise * 0.92 + peak * 0.08;
      }
      /** True when a piece carries speech: any sample above the gate
          for this microphone. Silence and level-meter mush are never
          sent to the recogniser (they answer "the audio file contains
          no speech"). */
      function pieceHasSpeech(samples, gate) {
        const at = gate || 0.03;
        for (let i = 0; i < samples.length; i++) if (Math.abs(samples[i]) > at) return true;
        return false;
      }
      /** True when the server found no speech in a piece: a click, a
          cough or a chair is louder than the gate and is no error. */
      function isNoSpeech(status, message) {
        return status === 400 && /contains no speech/i.test(message || '');
      }
      /** Joins dictated pieces into the text box: the recogniser puts
          a full stop after every piece, so a sentence cut into pieces
          reads as several sentences. A piece that continues the
          previous one (the previous text does not end a sentence, or
          this piece starts lower case) loses its leading full stop,
          and the join is a single space. */
      function joinDictated(base, piece) {
        let text = String(piece || '').trim();
        if (!text) return base || '';
        const cur = String(base || '');
        if (cur && !/[.!?]$/.test(cur.trimEnd()) && text.startsWith('. ')) text = text.slice(2).trimStart();
        if (cur && !/\s$/.test(cur)) return cur + ' ' + text;
        return cur + text;
      }
      /** The live microphone gate: silence before the first speech is
          bounded (pre-roll cap), silence after speech has started is
          always sent until the server reports the end of speech, so
          the server's 500 ms silence window is actually delivered.
          `state` is { heardSpeech, preRoll } and is updated in place.
          Returns true when this block must be sent. */
      function liveSendBlock(state, peak, blockLen) {
        if (peak > 0.01) { state.heardSpeech = true; state.preRoll = 0; return true; }
        if (state.heardSpeech) return true;
        if (state.preRoll >= 12000) return false;
        state.preRoll += blockLen;
        return true;
      }
      /** Read-aloud buffering, as one pure decision the scheduling code
          drives: it says when buffered sound may start and how long the
          buffer must be before the first sound, given how fast the
          server produces sound. State: `heardMs` sound arrived in all,
          `bufferedMs` sound waits unplayed, `started` whether any sound
          of this run has been scheduled, `rate` the measured production
          rate (seconds of sound per second of time, 0 until measured,
          capped at 2), `t0`/`t1` the arrival clock of the first and the
          latest piece. The caller feeds every arrival, starts the whole
          buffer when `ready` says so, and flushes at the end of a
          stream. After an underrun (the buffer emptied while the stream
          is still open) `started` goes false again through
          `noteUnderrun`, so playback collects afresh instead of
          resuming with scraps. */
      function newSpeechBuffer() {
        return { heardMs: 0, bufferedMs: 0, started: false, rate: 0, t0: 0, t1: 0, pieces: 0 };
      }
      /** One arrival of `pieceMs` milliseconds of sound at clock `nowMs`.
          Returns the state; the caller asks `speechReady` next. */
      function speechArrive(st, pieceMs, nowMs) {
        if (st.pieces === 0) st.t0 = nowMs;
        st.t1 = nowMs;
        st.pieces += 1;
        st.heardMs += pieceMs;
        st.bufferedMs += pieceMs;
        if (st.t1 > st.t0) {
          const measured = st.heardMs / (st.t1 - st.t0);
          if (measured > 0 && Number.isFinite(measured)) st.rate = Math.min(2, measured);
        }
        return st;
      }
      /** How much sound must be buffered before the first sound may
          start: enough to still be playing when the rest of the
          sentence has arrived at the measured rate, estimated from the
          text length (about 16 characters per second of speech), and
          at least 1.5 s. Without a measured rate (the first piece)
          the estimate alone decides. */
      function speechNeedMs(st, textChars) {
        const estimateMs = Math.max(0, (textChars || 0)) * 1000 / 16;
        // Before the first sound, buffer enough that the sound already
        // playing still covers the wait for the rest at the measured
        // production rate: starting with B ms of sound, after B ms of
        // playback B*rate ms more have arrived, so playback never
        // stalls when B + B*rate >= estimate, i.e. B >=
        // estimate/(1+rate). Without a measured rate only the floor
        // applies, and the underrun rule below collects again.
        let need = 1500;
        if (estimateMs > 0) {
          need = st.rate > 0 ? estimateMs / (1 + Math.min(2, st.rate)) : estimateMs * 0.6;
          need = Math.max(1500, need);
        }
        return Math.min(need, 8000);
      }
      /** True when the buffered sound may start now: at the end of a
          stream always; before the first sound, when the buffer covers
          `needMs`; while playing, when the buffer is ahead of the play
          head by more than one piece, so a slow stretch never shows as
          a gap (the caller holds the piece and the buffer grows). */
      function speechReady(st, needMs, atEnd) {
        if (atEnd) return st.bufferedMs > 0;
        if (!st.started) return st.bufferedMs >= needMs;
        return st.bufferedMs >= 250;
      }
      /** The play head ran past every scheduled source while the stream
          is still open: collect again before the next sound. */
      function speechUnderrun(st) {
        // Only the "started" flag resets: the pieces already
        // collected stay collected (the caller holds them in its
        // buffer), and the next start must pass the full threshold
        // again. Zeroing the count here would let the next scrap
        // through as if the buffer were full.
        st.started = false;
        return st;
      }
      /** Scheduling the scheduled pieces just took `ms` out of the
          buffer: the start counts as begun, the buffer drains. */
      function speechPlayed(st, ms) {
        st.started = true;
        st.bufferedMs = Math.max(0, st.bufferedMs - ms);
        return st;
      }
      // @pure-end

      // One state for the page's whole life (as monitorState in
      // monitor.js): a language load rebuilds this builder, and
      // everything the buttons touch must live here, not in a build's
      // closure. Handlers read through this object every click, and
      // `onceOn` replaces the stored handler (remove + re-add) so the
      // newest build's function is the one that runs.
      const VS = window.__voiceState || (window.__voiceState = {
        speakGeneration: 0, pending: 0, paused: false, serverAudioCtx: null,
        sources: [], speakBuffer: [], speakAt: 0, speakBuf: null, speaking: false,
        recognition: null, serverDictation: null, holdDown: false,
        live: null, livePlayAt: 0, liveSources: [],
        dictSeq: 0, dictNext: 0, dictAnswers: new Map(),
        liveHistory: [],
      });
      const KEY = 'fllm.studio.voice.v1';
      const TOUR_KEY = 'fllm.studio.tour.v1';
      const settings = Object.assign({ lang: '', voice: '', rate: 1, pitch: 1, auto: false, notify: true, sound: false, asked: false, source: 'server', serverVoice: '', inputDevice: '', outputDevice: '', browserDictation: false, dictationMode: 'toggle' }, (() => {
        try { return JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch { return {}; }
      })());
      const save = () => localStorage.setItem(KEY, JSON.stringify(settings));
      const LANGUAGES = [['', 'System language'], ['en-US', 'English (US)'], ['en-GB', 'English (UK)'], ['de-DE', 'German'], ['fr-FR', 'French'], ['es-ES', 'Spanish'],
        ['it-IT', 'Italian'], ['pt-BR', 'Portuguese (Brazil)'], ['nl-NL', 'Dutch'], ['pl-PL', 'Polish'], ['ru-RU', 'Russian'], ['tr-TR', 'Turkish'],
        ['ja-JP', 'Japanese'], ['ko-KR', 'Korean'], ['zh-CN', 'Chinese (Mandarin)'], ['hi-IN', 'Hindi'], ['ar-SA', 'Arabic']];
      const speechLang = () => settings.lang || navigator.language || 'en-US';

      // ---- server speech state (what /v1/models and /api/studio/status say) ----
      let speechInfo = { asr_loaded: false, tts_loaded: false, tts_error: null, voices: [], languages: [] };
      let speechOffers = [];
      async function refreshSpeechInfo() {
        try {
          const res = await apiFetch('/api/studio/status');
          if (res.ok) {
            const data = await res.json();
            if (data.speech) speechInfo = Object.assign(speechInfo, data.speech);
            if (data.speech_offers) speechOffers = data.speech_offers;
            return;
          }
        } catch { /* the page keeps its last answer */ }
        try {
          const res = await apiFetch('/v1/models');
          if (res.ok) {
            const data = await res.json();
            const first = (data.data || [])[0] || {};
            if (first.speech) speechInfo = Object.assign(speechInfo, first.speech);
          }
        } catch { /* no server: nothing loaded */ }
      }
      function fmtBytes(n) {
        if (!n) return '';
        const units = ['B', 'KB', 'MB', 'GB'];
        let v = Number(n), i = 0;
        while (v >= 1000 && i < units.length - 1) { v /= 1000; i++; }
        return `${v.toFixed(1)} ${units[i]}`;
      }
      async function loadSpeechRole(role) {
        toast(tr('Downloading and loading {0}…', role));
        try {
          // memory first (the server's machine), then the queued download
          // with progress, and only then the restart through /voice/load
          const need = ({ asr: 2200000000, tts: 3000000000 })[role] || 0;
          const hub = await (await apiFetch('/api/studio/models')).json().catch(() => ({}));
          if (hub.available_memory_bytes && hub.available_memory_bytes < need) {
            toast(tr('Not enough memory on the server to load this speech model.'));
            return;
          }
          const spec = role === 'asr' ? 'hf://Qwen/Qwen3-ASR-0.6B' : 'hf://Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice';
          const pull = await apiFetch('/api/studio/models/pull', { method: 'POST', body: { model: spec } });
          if (!pull.ok) { toast(tr('The speech model could not be loaded: {0}', pull.status)); return; }
          const downloadId = (await pull.json().catch(() => ({}))).id;
          let done = false;
          for (let i = 0; i < 900 && !done; i++) {
            await new Promise((r) => setTimeout(r, 2000));
            const prog = await (await apiFetch('/api/studio/models/progress')).json().catch(() => ({}));
            // Only this load's own download counts: an older finished
            // download in the list must not restart the server before
            // the speech model itself is there.
            const mine = downloadId ? (prog.downloads || []).find((d) => d.id === downloadId) : null;
            if (mine && mine.state === 'failed') { toast(tr('The speech model could not be loaded: {0}', mine.error || tr('download failed'))); return; }
            if (mine && mine.state === 'done') done = true;
          }
          if (!done) { toast(tr('The speech model could not be loaded: {0}', tr('download did not finish'))); return; }
          const res = await apiFetch('/api/studio/voice/load', { method: 'POST', body: { role } });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { toast(tr('The speech model could not be loaded: {0}', (data.error && data.error.message) || res.status)); return; }
          if (data.status === 'restart_failed') { toast(tr('The speech model could not be loaded: {0}', data.error || tr('the new server did not start'))); return; }
          toast(tr('The server restarts with the speech model; it answers again in a moment.'));
          let tries = 0;
          const wait = setInterval(async () => {
            tries++;
            try {
              const st = await apiFetch('/api/studio/status');
              if (st.ok) {
                clearInterval(wait);
                await refreshSpeechInfo();
                if (typeof window.showVoicePane === 'function') window.showVoicePane();
                updateVoiceButtons();
              }
            } catch { /* still restarting */ }
            if (tries > 120) clearInterval(wait);
          }, 2000);
        } catch (e) {
          toast(tr('The speech model could not be loaded: {0}', e.message));
        }
      }
      // Listeners on elements that survive a rebuild (the microphone and
      // speak buttons, the live controls, the tour, the document) are
      // attached once per element: the builder runs again after a
      // language load (`rebuild_voiceAndAlerts`) while those elements
      // stay, so an unguarded addEventListener gave one click two
      // (English) or three (German) handlers - the microphone opened
      // two or three times per click. `onceOn(el, key, type, fn)` keeps
      // exactly one handler per (element, kind) no matter how often the
      // builder runs; elements the builder recreates (the settings
      // pane) need no guard because their listeners die with them. The
      // map itself is page-wide (built once): a per-build map would
      // forget every element on the first rebuild.
      const onceHandlers = window.__fllmOnceHandlers || (window.__fllmOnceHandlers = new WeakMap());
      function onceOn(el, key, type, fn) {
        if (!el) return;
        let byKey = onceHandlers.get(el);
        if (!byKey) { byKey = new Map(); onceHandlers.set(el, byKey); }
        const prev = byKey.get(key);
        if (prev && typeof el.removeEventListener === 'function') { try { el.removeEventListener(type, prev); } catch { /* already gone */ } }
        byKey.set(key, fn);
        el.addEventListener(type, fn);
      }
      function offerRow(role, text) {
        const offer = (speechOffers || []).find((o) => o.role === role) || {};
        const size = offer.size_bytes ? ` (${fmtBytes(offer.size_bytes)})` : '';
        return `<div class="app-card-item"><div class="app-item-info"><div class="app-item-desc">${text}${size}</div></div><div class="app-item-actions"><button class="btn btn-sm btn-secondary" data-voice-load="${role}">${tr('Download and load')}</button></div></div>`;
      }
      // the document and the tour buttons stay across rebuilds: onceOn
      // keeps one handler each
      onceOn(document, 'voiceLoadDelegation', 'click', (e) => {
        const b = e.target.closest && e.target.closest('[data-voice-load]');
        if (b) loadSpeechRole(b.dataset.voiceLoad);
      });

      // ---- read aloud: the server's voice first (streamed SSE), the
      // system's only when the person chose it in the settings ----
      const synth = window.speechSynthesis;
      const updateSpeakButton = () => {
        // Visible from the click on "read aloud" until the last sample
        // has played or Stop was pressed: `speaking` is set there and
        // cleared only on stop, on the last source ending with nothing
        // buffered, or on an error. The number of scheduled sources
        // alone blinks while the server produces sound in pieces.
        const show = VS.speaking || VS.pending > 0;
        $('btnStopSpeaking').style.display = show ? '' : 'none';
        const pb = $('btnPauseSpeaking');
        if (pb) {
          pb.style.display = show ? '' : 'none';
          pb.title = tr(VS.paused ? 'Resume' : 'Pause');
          pb.setAttribute('aria-label', pb.title);
        }
      };
      function stopServerSpeech() {
        for (const s of VS.sources) { try { s.stop(); } catch { /* already ended */ } try { s.disconnect(); } catch { /* gone */ } }
        VS.sources = [];
        VS.speakBuffer = [];
        if (VS.serverAudioCtx) { try { VS.serverAudioCtx.close(); } catch { /* already closed */ } VS.serverAudioCtx = null; }
      }
      window.fllmStopSpeaking = () => {
        VS.speakGeneration++;
        VS.pending = 0;
        VS.paused = false;
        VS.speaking = false;
        VS.speakBuffer = [];
        VS.speakBuf = null;
        stopServerSpeech();
        if (synth) synth.cancel();
        updateSpeakButton();
      };
      async function speakWithServer(parts, generation) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) throw new Error(tr('This browser cannot play sound.'));
        if (!VS.serverAudioCtx || VS.serverAudioCtx.state === 'closed') VS.serverAudioCtx = new AC();
        let at = VS.speakAt > VS.serverAudioCtx.currentTime ? VS.speakAt : VS.serverAudioCtx.currentTime;
        for (const part of parts) {
          if (generation !== VS.speakGeneration) return;
          while (VS.paused && generation === VS.speakGeneration) await new Promise((r) => setTimeout(r, 60));
          if (generation !== VS.speakGeneration) return;
          const body = { input: part, response_format: 'wav', stream_format: 'sse', speed: Number(settings.rate) || 1 };
          if (settings.serverVoice) body.voice = settings.serverVoice;
          const langName = speechLang().split('-')[0].toLowerCase();
          body.language = { de: 'german', en: 'english', fr: 'french', es: 'spanish', it: 'italian', pt: 'portuguese', nl: 'dutch', pl: 'polish', ru: 'russian', tr: 'turkish', ja: 'japanese', ko: 'korean', zh: 'chinese', hi: 'hindi', ar: 'arabic' }[langName] || langName;
          const res = await apiFetch('/v1/audio/speech', { method: 'POST', body });
          if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error((data.error && (data.error.message || data.message) || data.message) || tr('The voice refused the text'));
          }
          const reader = res.body.getReader();
          const dec = new TextDecoder();
          let buf = '';
          // Header once, then PCM at that rate: the pieces after the
          // first carry no header, so each is played as PCM at the rate
          // the header named. An odd byte at a piece end is carried to
          // the next piece.
          let header = null; // { rate, dataAt }
          let pendingBytes = new Uint8Array(0);
          if (!VS.speakBuf) VS.speakBuf = newSpeechBuffer();
          const sbuf = VS.speakBuf;
          const needMs = speechNeedMs(sbuf, part.length);
          // Starts every buffered piece back to back from the play head
          // and counts the run as begun. Sources already scheduled keep
          // their own ends; a fresh start goes at the play head, which
          // is clamped to now, so a piece never starts in the past.
          const flushBuffered = (fromAt) => {
            if (!VS.speakBuffer.length || !VS.serverAudioCtx) return fromAt;
            const buffered = VS.speakBuffer.splice(0, VS.speakBuffer.length);
            let cursor = Math.max(fromAt, VS.serverAudioCtx.currentTime);
            let playedMs = 0;
            for (const buf of buffered) {
              const src = VS.serverAudioCtx.createBufferSource();
              src.buffer = buf;
              src.connect(VS.serverAudioCtx.destination);
              src.start(cursor);
              cursor += buf.duration;
              playedMs += buf.duration * 1000;
              VS.sources.push(src);
              VS.pending += 1;
              updateSpeakButton();
              src.onended = () => {
                VS.sources = VS.sources.filter((x) => x !== src);
                if (generation === VS.speakGeneration) {
                  VS.pending = Math.max(0, VS.pending - 1);
                  if (!VS.pending && !VS.speakBuffer.length) VS.speaking = false;
                  updateSpeakButton();
                }
              };
            }
            speechPlayed(sbuf, playedMs);
            at = cursor;
            VS.speakAt = at;
            return at;
          };
          const playBytes = (bytes) => {
            const pcm = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
            if (!pcm.length) return;
            const audio = VS.serverAudioCtx.createBuffer(1, pcm.length, header.rate);
            const ch = audio.getChannelData(0);
            for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
            VS.speakBuffer.push(audio);
            speechArrive(sbuf, audio.duration * 1000, VS.serverAudioCtx.currentTime * 1000);
            VS.speaking = true;
            updateSpeakButton();
            // Hold the pieces while the buffer is still filling. The
            // play head is the end of the scheduled sound (`at`); when
            // it has passed and sound is buffered, the stream underran:
            // collect again instead of starting a scrap.
            if (sbuf.started && at < VS.serverAudioCtx.currentTime) speechUnderrun(sbuf);
            if (speechReady(sbuf, speechNeedMs(sbuf, part.length), false)) flushBuffered(at);
          };
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            // While pieces are held, the stream may be waiting on us
            // either way; nothing pauses the reader here. If the play
            // head passed while we waited for the network, the next
            // arrival re-collects (playBytes above).
            if (generation !== VS.speakGeneration) { try { reader.cancel(); } catch { /* gone */ } return; }
            buf += dec.decode(value, { stream: true });
            let idx;
            while ((idx = buf.indexOf('\n\n')) >= 0) {
              const block = buf.slice(0, idx); buf = buf.slice(idx + 2);
              for (const line of block.split('\n')) {
                if (!line.startsWith('data:')) continue;
                const data = line.slice(5).trim();
                if (data === '[DONE]') continue;
                let ev; try { ev = JSON.parse(data); } catch { continue; }
                if (ev.type === 'audio.delta' && (ev.audio || ev.delta)) {
                  const bin = atob(ev.audio || ev.delta);
                  const bytes = new Uint8Array(bin.length);
                  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
                  // Carry the odd byte over to the next piece.
                  const joined = new Uint8Array(pendingBytes.length + bytes.length);
                  joined.set(pendingBytes, 0); joined.set(bytes, pendingBytes.length);
                  if (!header) {
                    let pos = 12, rate = 0, found = -1;
                    while (pos + 8 <= joined.length) {
                      const id = String.fromCharCode(joined[pos], joined[pos + 1], joined[pos + 2], joined[pos + 3]);
                      const len = joined[pos + 4] | (joined[pos + 5] << 8) | (joined[pos + 6] << 16) | (joined[pos + 7] << 24);
                      pos += 8;
                      if (id === 'fmt ' && len >= 16 && pos + 16 <= joined.length) {
                        rate = joined[pos + 4] | (joined[pos + 5] << 8) | (joined[pos + 6] << 16) | (joined[pos + 7] << 24);
                      }
                      if (id === 'data') { found = pos; break; }
                      if (pos + len > joined.length) break;
                      pos += len + (len % 2);
                    }
                    if (found < 0 || !rate) { pendingBytes = joined; continue; }
                    header = { rate, dataAt: found };
                    const body = joined.subarray(found);
                    const whole = body.length - (body.length % 2);
                    playBytes(body.subarray(0, whole));
                    pendingBytes = body.subarray(whole).slice();
                  } else {
                    const whole = joined.length - (joined.length % 2);
                    playBytes(joined.subarray(0, whole));
                    pendingBytes = joined.subarray(whole).slice();
                  }
                } else if (ev.type === 'audio.error') {
                  throw new Error(ev.message || (ev.error && ev.error.message) || tr('The voice failed'));
                }
              }
            }
          }
          if (generation !== VS.speakGeneration) return;
          // End of this sentence's stream: whatever is buffered plays
          // now, back to back after what is already scheduled.
          if (VS.speakBuffer.length && VS.serverAudioCtx) {
            speechReady(sbuf, speechNeedMs(sbuf, part.length), true);
            flushBuffered(at);
          }
          updateSpeakButton();
        }
        if (generation === VS.speakGeneration && !VS.speakBuffer.length && !VS.pending) VS.speaking = false;
        updateSpeakButton();
      }
      window.fllmSpeak = async (text) => {
        window.fllmStopSpeaking();
        const parts = chunkForSpeech(stripForSpeech(text));
        if (!parts.length) return;
        const generation = ++VS.speakGeneration;
        VS.pending = Math.max(VS.pending, 1);
        VS.speaking = true;
        VS.speakBuf = newSpeechBuffer();
        updateSpeakButton();
        if (settings.source === 'system') {
          if (!synth || typeof SpeechSynthesisUtterance === 'undefined') { toast(tr('This browser cannot read aloud.')); VS.pending = 0; VS.speaking = false; updateSpeakButton(); return; }
          const chosen = synth.getVoices().find((v) => v.voiceURI === settings.voice);
          const done = () => { if (generation === VS.speakGeneration) { VS.pending = Math.max(0, VS.pending - 1); if (!VS.pending) VS.speaking = false; updateSpeakButton(); } };
          for (const part of parts) {
            const u = new SpeechSynthesisUtterance(part);
            u.lang = chosen ? chosen.lang : speechLang();
            if (chosen) u.voice = chosen;
            u.rate = Number(settings.rate) || 1;
            u.pitch = Number(settings.pitch) || 1;
            u.onend = done;
            u.onerror = done;
            VS.pending++;
            synth.speak(u);
          }
          updateSpeakButton();
          return;
        }
        if (!speechInfo.tts_loaded) {
          toast(tr("No voice is loaded on the server. Load one in Settings, Voice and alerts, or choose the computer's own voice there."));
          VS.pending = 0;
          VS.speaking = false;
          updateSpeakButton();
          return;
        }
        VS.pending = 0;
        try {
          await speakWithServer(parts, generation);
        } catch (e) {
          if (generation === VS.speakGeneration) { toast(tr('Reading aloud stopped: {0}', e.message)); VS.pending = 0; VS.paused = false; VS.speaking = false; updateSpeakButton(); }
        }
      };
      onceOn($('btnStopSpeaking'), 'stopSpeaking', 'click', window.fllmStopSpeaking);
      const pauseBtn = $('btnPauseSpeaking');
      if (pauseBtn) onceOn(pauseBtn, 'pauseSpeaking', 'click', () => {
        if (settings.source === 'system' && synth) { if (VS.paused) synth.resume(); else synth.pause(); }
        VS.paused = !VS.paused;
        // the server voice holds by suspending its context: the
        // scheduled sound stops where it is and resumes mid-word
        if (VS.serverAudioCtx) { try { if (VS.paused) void VS.serverAudioCtx.suspend(); else void VS.serverAudioCtx.resume(); } catch { /* gone */ } }
        updateSpeakButton();
      });
      onceOn(window, 'escStopSpeaking', 'keydown', (e) => { if (e.key === 'Escape' && (VS.speaking || VS.pending > 0)) window.fllmStopSpeaking(); });

      // ---- dictation: the server's recogniser over getUserMedia +
      // AudioWorklet (HTTPS or localhost). The browser's own recognition
      // runs only when the person explicitly chose it in the settings,
      // with its privacy note beside the choice. ----
      const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      let recognition = VS.recognition;
      let serverDictation = VS.serverDictation;
      let holdDown = VS.holdDown;
      // recognition/serverDictation/holdDown are mirrored into VS at
      // every change below, so a rebuild (which re-reads VS here) and
      // every handler always see the one dictation of the page.
      const micButton = $('btnMic');
      const levelFill = $('dictationLevelFill');
      const levelBox = $('dictationLevel');
      function setDictationLevel(v) {
        const pct = Math.round(Math.min(1, Math.max(0, v)) * 100);
        if (levelFill) levelFill.style.width = pct + '%';
        if (levelBox) { levelBox.style.display = ''; levelBox.setAttribute('aria-valuenow', String(pct)); }
      }
      function hideDictationLevel() { if (levelBox) levelBox.style.display = 'none'; }
      function stopDictation(hard) {
        if (VS.recognition) {
          const r = VS.recognition;
          VS.recognition = null; recognition = null;
          micButton.classList.remove('recording');
          try { if (hard) r.abort(); else r.stop(); } catch { /* already stopped */ }
        }
        if (VS.serverDictation) {
          const d = VS.serverDictation;
          VS.serverDictation = null; serverDictation = null;
          micButton.classList.remove('recording');
          hideDictationLevel();
          clearTimeout(d.timer);
          try { d.stream.getTracks().forEach((t) => t.stop()); } catch { /* gone */ }
          try { d.ctx.close(); } catch { /* gone */ }
          try { if (d.workletUrl && d.workletUrl.startsWith('blob:')) URL.revokeObjectURL(d.workletUrl); } catch { /* gone */ }
          if (!hard && d.samples.length && pieceHasSpeech(d.samples, dictationGate(d.noise))) void sendDictation(d);
        }
      }
      function wavFromSamples(samples, rate) {
        const bytesPer = 2;
        const buf = new ArrayBuffer(44 + samples.length * bytesPer);
        const view = new DataView(buf);
        const wstr = (o, t) => { for (let i = 0; i < t.length; i++) view.setUint8(o + i, t.charCodeAt(i)); };
        wstr(0, 'RIFF'); view.setUint32(4, 36 + samples.length * bytesPer, true); wstr(8, 'WAVE');
        wstr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
        view.setUint32(24, rate, true); view.setUint32(28, rate * bytesPer, true); view.setUint16(32, bytesPer, true); view.setUint16(34, 16, true);
        wstr(36, 'data'); view.setUint32(40, samples.length * bytesPer, true);
        for (let i = 0; i < samples.length; i++) {
          const s = Math.max(-1, Math.min(1, samples[i]));
          view.setInt16(44 + i * bytesPer, Math.round(s * 32767), true);
        }
        return new Blob([buf], { type: 'audio/wav' });
      }
      async function sendDictation(d) {
        const samples = d.samples;
        // A piece without speech is never sent: sending the silent
        // rest after the last sentence would only bring back "the
        // audio file contains no speech".
        if (!samples.length || !pieceHasSpeech(samples, dictationGate(d.noise))) return;
        const seq = VS.dictSeq++;
        const deliver = (text, error) => {
          VS.dictAnswers.set(seq, { text, error });
          while (VS.dictAnswers.has(VS.dictNext)) {
            const got = VS.dictAnswers.get(VS.dictNext);
            VS.dictAnswers.delete(VS.dictNext);
            VS.dictNext++;
            if (got.error) { toast(tr('Dictation could not be understood: {0}', got.error)); continue; }
            const field = $('chatTextarea');
            if (got.text) {
              field.value = joinDictated(field.value, got.text);
              field.dispatchEvent(new Event('input', { bubbles: true }));
            }
          }
        }
        const field = $('chatTextarea');
        const wav = wavFromSamples(samples, 16000);
        const form = new FormData();
        form.append('file', wav, 'dictation.wav');
        form.append('response_format', 'json');
        const langName = ({ de: 'german', en: 'english', fr: 'french', es: 'spanish', it: 'italian', pt: 'portuguese', nl: 'dutch', pl: 'polish', ru: 'russian', tr: 'turkish', ja: 'japanese', ko: 'korean', zh: 'chinese', hi: 'hindi', ar: 'arabic' })[speechLang().split('-')[0].toLowerCase()];
        if (langName) form.append('language', langName);
        // The text dictated so far goes along as context: names and
        // words the speaker already used are recognised the same way
        // in the next piece (the route takes `prompt`).
        const context = (d.base || '').trim() || (field.value || '').trim();
        if (context) form.append('prompt', context.slice(-500));
        try {
          const res = await apiFetch('/v1/audio/transcriptions', { method: 'POST', body: form });
          const data = await res.json().catch(() => ({}));
          const refusal = (data.error && data.error.message) || String(res.status);
          if (!res.ok) { deliver('', isNoSpeech(res.status, refusal) ? null : refusal); return; }
          // Answers arrive out of order (a short piece is recognised
          // faster): deliver() inserts strictly in speech order, so
          // the box reads as spoken.
          deliver((data.text || '').trim(), null);
        } catch (e) {
          deliver('', e.message);
        }
      }
      // Watches the level for the automatic end of speech: 1.4 s
      // under this microphone's gate after speech (a thinking pause
      // keeps the sentence together). The noise estimate follows the
      // quiet blocks before speech, so the gate fits this room.
      function feedDictation(d, samples16k) {
        d.samples.push(...samples16k);
        let peak = 0;
        for (const s of samples16k) peak = Math.max(peak, Math.abs(s));
        setDictationLevel(peak);
        const gate = dictationGate(d.noise);
        if (peak > gate) { d.spoke = true; d.quietSince = null; }
        else {
          if (!d.spoke) d.noise = dictationNoise(d.noise, peak);
          else if (d.quietSince === null) d.quietSince = d.samples.length - samples16k.length;
        }
        if (d.spoke && d.samples.length) {
          const cut = dictationCut(d.samples, d.quietSince, 16000);
          if (cut && pieceHasSpeech(cut.piece, gate)) {
            const piece = { samples: cut.piece, base: d.base, stream: d.stream, ctx: d.ctx, workletUrl: d.workletUrl, timer: 0, noise: d.noise };
            // One cut: the samples before it are sent, the ones after
            // stay buffered unsent. Nothing is sent twice.
            d.samples = cut.rest;
            d.spoke = false;
            d.quietSince = null;
            void sendDictation(piece);
            return;
          }
        }
      }
      async function startServerDictation() {
        if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          toast(tr('The microphone needs HTTPS or localhost in this browser.'));
          return;
        }
        if (!speechInfo.asr_loaded) {
          toast(tr('No recogniser is loaded on the server. Load one in Settings, Voice and alerts.'));
          return;
        }
        let stream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, deviceId: settings.inputDevice ? { exact: settings.inputDevice } : undefined },
          });
        } catch (e) {
          toast(e && e.name === 'NotAllowedError'
            ? tr('The microphone is blocked. Allow it for this page in the browser or system settings.')
            : tr('No microphone was found.'));
          return;
        }
        stream.getAudioTracks().forEach((t) => {
          if (t.onended === null) t.onended = () => { if (serverDictation) stopDictation(false); };
          t.addEventListener('ended', () => { if (serverDictation) stopDictation(false); });
        });
        const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        const source = ctx.createMediaStreamSource(stream);
        // The worklet is a file of the server: under the page
        // policy a blob: module is refused and the microphone stayed
        // open with nothing happening. A failure here is shown and the
        // microphone is closed again, never left half-open.
        let node;
        try {
          await ctx.audioWorklet.addModule('/studio/voice-worklet.js');
          node = new AudioWorkletNode(ctx, 'fllm-capture');
        } catch (e) {
          try { stream.getTracks().forEach((t) => t.stop()); } catch { /* gone */ }
          try { await ctx.close(); } catch { /* gone */ }
          toast(tr('The microphone could not start in this browser: {0}', e.message));
          return;
        }
        const workletUrl = '/studio/voice-worklet.js';
        const field = $('chatTextarea');
        const d = {
          stream, ctx, source, node, workletUrl,
          samples: [], base: field.value, spoke: false, quietSince: null, noise: 0,
          timer: setTimeout(() => { if (VS.serverDictation === d) stopDictation(false); }, 180000),
        };
        serverDictation = d; VS.serverDictation = d;
        node.port.onmessage = (ev) => { if (VS.serverDictation === d) feedDictation(d, ev.data); };
        source.connect(node);
        node.connect(ctx.destination);
        micButton.classList.add('recording');
        micButton.title = tr('Listening…');
        field.focus();
      }
      function startDictation() {
        if (settings.browserDictation && Recognition) { startBrowserDictation(); return; }
        void startServerDictation();
      }
      function startBrowserDictation() {
        const field = $('chatTextarea');
        const base = field.value;
        const r = new Recognition();
        r.lang = speechLang();
        r.interimResults = true;
        r.continuous = true;
        r.onresult = (ev) => {
          let text = '';
          for (let i = 0; i < ev.results.length; i++) text += ev.results[i][0].transcript;
          field.value = base + (base && text && !/\s$/.test(base) ? ' ' : '') + text.trimStart();
          field.dispatchEvent(new Event('input', { bubbles: true }));
        };
        r.onerror = (ev) => {
          const messages = {
            'not-allowed': tr('The microphone is blocked. Allow it for this page in the browser or system settings.'),
            'service-not-allowed': tr('Speech recognition is not allowed here. Check the privacy settings of the browser or system.'),
            'audio-capture': tr('No microphone was found.'),
            network: tr('The speech service of the browser could not be reached. Most browsers need an internet connection for it.'),
            'language-not-supported': tr('This browser cannot recognize the chosen language.'),
          };
          if (ev.error !== 'no-speech' && ev.error !== 'aborted') toast(messages[ev.error] || tr('Dictation stopped ({0}).', ev.error));
        };
        r.onend = () => { if (recognition === r) { recognition = null; VS.recognition = null; micButton.classList.remove('recording'); } };
        recognition = r; VS.recognition = r;
        micButton.classList.add('recording');
        field.focus();
        try { r.start(); } catch (e) { recognition = null; VS.recognition = null; micButton.classList.remove('recording'); toast(tr('Dictation could not start: {0}', e.message)); }
      }
      function updateVoiceButtons() {
        const secure = window.isSecureContext && navigator.mediaDevices && navigator.mediaDevices.getUserMedia;
        // the server recogniser when loaded; the browser's only when chosen
        micButton.style.display = (speechInfo.asr_loaded || (settings.browserDictation && Recognition)) && secure ? '' : 'none';
        micButton.title = tr('Dictate with the microphone');
      }
      onceOn(micButton, 'micClick', 'click', () => { if (settings.dictationMode === 'hold') return; if (VS.recognition || VS.serverDictation) stopDictation(false); else startDictation(); });
      // hold-to-talk: press opens, release sends everything recorded
      onceOn(micButton, 'micDown', 'pointerdown', (e) => { if (settings.dictationMode === 'hold' && !VS.serverDictation) { try { micButton.setPointerCapture(e.pointerId); } catch { /* no capture on this pointer */ } holdDown = true; VS.holdDown = true; void startServerDictation().then(() => { if (!VS.holdDown) stopDictation(false); }); } });
      onceOn(micButton, 'micUp', 'pointerup', () => { if (settings.dictationMode === 'hold') { holdDown = false; VS.holdDown = false; if (VS.serverDictation) stopDictation(false); } });
      onceOn(micButton, 'micCancel', 'pointercancel', () => { if (settings.dictationMode === 'hold') { holdDown = false; VS.holdDown = false; if (VS.serverDictation) stopDictation(false); } });
      // sending ends the dictation, or a late result would bring the sent text back
      onceOn($('chatTextarea'), 'sendEndsDictation', 'keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) stopDictation(true); });
      onceOn($('btnSendChat'), 'sendEndsDictation', 'click', () => stopDictation(true));
      refreshSpeechInfo().then(updateVoiceButtons);

      // ---- live conversation over /v1/realtime ----
      // The conversation object lives in VS (page life): after a
      // language load the buttons must reach the conversation that is
      // actually open, not the first build's empty slot.
      let live = VS.live;
      const setLive = (v) => { live = v; VS.live = v; };
      const liveStateEl = () => $('liveState');
      function setLiveState(text) {
        if (live && live.muted && text !== tr('Conversation ended')) return;
        const el = liveStateEl();
        if (el) el.textContent = text;
        if (live) live.state = text;
      }
      function liveLevel(v) {
        const fill = $('liveLevelFill');
        const box = $('liveLevel');
        const pct = Math.round(Math.min(1, Math.max(0, v)) * 100);
        if (fill) fill.style.width = pct + '%';
        if (box) box.setAttribute('aria-valuenow', String(pct));
      }
      function appendLiveTurn(user, assistant) {
        const host = $('liveTranscript');
        if (!host) return;
        const mk = (who, text) => {
          const d = document.createElement('div');
          d.textContent = text;
          host.appendChild(d);
        };
        if (user) mk('You:', user);
        if (assistant) mk('fLLM:', assistant);
        host.scrollTop = host.scrollHeight;
        saveLiveChat(user, assistant);
      }
      const liveHistory = VS.liveHistory;
      function saveLiveChat(user, assistant) {
        if (user || assistant) liveHistory.push({ u: user || '', a: assistant || '' });
        // the conversation is kept as a normal chat thread of the page
        try {
          const t = currentThread();
          if (!t) return;
          if (user) t.messages.push({ role: 'user', content: user });
          if (assistant) t.messages.push({ role: 'assistant', content: assistant });
          if (!t.title || t.title === tr('New chat')) t.title = user ? user.slice(0, 60) : t.title;
          saveThreadsNow();
          renderThreadList();
        } catch { /* threads live in chat.js; a failure here loses only the save */ }
      }
      function liveWsUrl() {
        const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
        return `${proto}//${location.host}/v1/realtime`;
      }
      async function openLiveSocket(retry) {
        const proto = liveWsUrl();
        const protocols = state.apiKey ? [`openai-insecure-api-key.${state.apiKey}`, 'realtime'] : ['realtime'];
        let ws;
        try { ws = new WebSocket(proto, protocols); }
        catch (e) { setLiveState(tr('Reconnecting…')); scheduleLiveReconnect(retry); return; }
        live.ws = ws;
        ws.onopen = () => {
          live.reconnects = 0;
          const langName = ({ de: 'german', en: 'english', fr: 'french', es: 'spanish', it: 'italian', pt: 'portuguese', nl: 'dutch', pl: 'polish', ru: 'russian', tr: 'turkish', ja: 'japanese', ko: 'korean', zh: 'chinese', hi: 'hindi', ar: 'arabic' })[speechLang().split('-')[0].toLowerCase()] || '';
          const session = {
            type: 'realtime', output_modalities: ['audio', 'text'],
            audio: {
              input: { format: { type: 'audio/pcm', rate: 24000 }, transcription: { model: 'qwen3-asr', language: langName }, turn_detection: { type: 'server_vad', threshold: 0.5, prefix_padding_ms: 300, silence_duration_ms: 500 } },
              output: { format: { type: 'audio/pcm', rate: 24000 }, voice: settings.serverVoice || undefined },
            },
          };
          if (!langName) delete session.audio.input.transcription.language;
          if (!settings.serverVoice) delete session.audio.output.voice;
          ws.send(JSON.stringify({ type: 'session.update', session }));
          // replay finished turns: a new session has forgotten them
          for (const t of liveHistory) {
            if (t.u) ws.send(JSON.stringify({ type: 'conversation.item.create', item: { type: 'message', role: 'user', content: [{ type: 'input_text', text: t.u }] } }));
            if (t.a) ws.send(JSON.stringify({ type: 'conversation.item.create', item: { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: t.a }] } }));
          }
          setLiveState(tr('Listening…'));
        };
        ws.onmessage = (ev) => {
          let data; try { data = JSON.parse(ev.data); } catch { return; }
          live = VS.live;
          handleLiveEvent(data);
        };
        ws.onclose = () => {
          live = VS.live;
          if (!live || live.closed) return;
          if (ws._fatal) { toast(tr('The conversation was refused: {0}', ws._fatalReason || '')); stopLive(); return; }
          setLiveState(tr('Reconnecting…'));
          scheduleLiveReconnect(retry);
        };
        ws.onerror = () => { try { ws.close(); } catch { /* gone */ } };
      }
      function scheduleLiveReconnect(retry) {
        if (!live || live.closed) return;
        const wait = Math.min(10000, 500 * Math.pow(2, Math.min(4, live.reconnects || 0)));
        live.reconnects = (live.reconnects || 0) + 1;
        clearTimeout(live.timer);
        live.timer = setTimeout(() => { if (live && !live.closed) void openLiveSocket(true); }, wait);
      }
      function handleLiveEvent(data) {
        if (!live) return;
        if (data && data.type === 'input_audio_buffer.speech_started') { live.turnOpen = true; live.heardSpeech = true; }
        if (data && (data.type === 'input_audio_buffer.speech_stopped' || data.type === 'input_audio_buffer.committed')) live.turnOpen = false;
        for (const a of liveEventActions(data, live)) {
          if (a.do === 'state') { if (!live.muted || a.text === 'Listening…') setLiveState(tr(a.text)); }
          else if (a.do === 'userLive') { const el = $('liveUserLive'); if (el) el.textContent = live.userLive; }
          else if (a.do === 'userClear') { const el = $('liveUserLive'); if (el) el.textContent = ''; }
          else if (a.do === 'play') playLiveAudio(a.b64);
          else if (a.do === 'stopSources') stopLiveSources();
          else if (a.do === 'turn') appendLiveTurn(a.user, a.reply);
          else if (a.do === 'drain') {
            if (!live.muted) setLiveState(VS.livePlayAt > (live.playerCtx ? live.playerCtx.currentTime : 0) + 0.05 ? tr('Speaking…') : tr('Listening…'));
          }
          else if (a.do === 'fatal') {
            if (live.ws) { live.ws._fatal = true; live.ws._fatalReason = a.message; try { live.ws.close(); } catch { /* gone */ } }
            return;
          }
          else if (a.do === 'toast') toast(a.message || tr('The conversation failed'));
        }
      }
      function stopLiveSources() {
        for (const src of VS.liveSources) { try { src.stop(); } catch { /* already ended */ } try { src.disconnect(); } catch { /* gone */ } }
        VS.liveSources = [];
        VS.livePlayAt = 0;
      }
      function playLiveAudio(b64) {
        if (!live || !live.playerCtx) return;
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const pcm = new Int16Array(bytes.buffer, 0, Math.floor(bytes.byteLength / 2));
        const ctx = live.playerCtx;
        const buffer = ctx.createBuffer(1, pcm.length, 24000);
        const ch = buffer.getChannelData(0);
        for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src._sink = null;
        // the chosen speaker when the browser offers setSinkId
        if (settings.outputDevice && typeof ctx.setSinkId === 'function') {
          try { const pr = ctx.setSinkId(settings.outputDevice); if (pr && pr.catch) pr.catch(() => {}); } catch { /* stays on the default */ }
        }
        src.connect(ctx.destination);
        const now = ctx.currentTime;
        if (VS.livePlayAt < now) VS.livePlayAt = now;
        src.start(VS.livePlayAt);
        VS.livePlayAt += buffer.duration;
        VS.liveSources.push(src);
        src.onended = () => { VS.liveSources = VS.liveSources.filter((x) => x !== src); };
      }
      async function startLiveCapture() {
        if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          toast(tr('The microphone needs HTTPS or localhost in this browser.'));
          return false;
        }
        let stream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, deviceId: settings.inputDevice ? { exact: settings.inputDevice } : undefined },
          });
        } catch (e) {
          toast(e && e.name === 'NotAllowedError'
            ? tr('The microphone is blocked. Allow it for this page in the browser or system settings.')
            : tr('No microphone was found.'));
          return false;
        }
        stream.getAudioTracks().forEach((t) => t.addEventListener('ended', () => {
          if (live && !live.closed) { setLiveState(tr('Reconnecting…')); void startLiveCapture(); }
        }));
        const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
        const source = ctx.createMediaStreamSource(stream);
        let node;
        try {
          await ctx.audioWorklet.addModule('/studio/voice-worklet.js');
          node = new AudioWorkletNode(ctx, 'fllm-live');
        } catch (e) {
          try { stream.getTracks().forEach((t) => t.stop()); } catch { /* gone */ }
          try { await ctx.close(); } catch { /* gone */ }
          toast(tr('The microphone could not start in this browser: {0}', e.message));
          return false;
        }
        const workletUrl = '/studio/voice-worklet.js';
        live.stream = stream; live.ctx = ctx; live.source = source; live.node = node; live.workletUrl = workletUrl;
        node.port.onmessage = (ev) => {
          if (!VS.live || VS.live.closed || VS.live.muted || !VS.live.ws || VS.live.ws.readyState !== 1) return;
          const samples = ev.data;
          let peak = 0;
          for (const s of samples) peak = Math.max(peak, Math.abs(s));
          // Silence before speech is bounded to the pre-roll (0.5 s);
          // once speech was heard, silence keeps flowing until the
          // server reports the end of speech, so its 500 ms silence
          // window is delivered and the turn ends without a second
          // utterance.
          if (!liveSendBlock(VS.live, peak, samples.length)) return;
          liveLevel(peak);
          const bytes = new Uint8Array(samples.length * 2);
          const view = new DataView(bytes.buffer);
          for (let i = 0; i < samples.length; i++) view.setInt16(i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
          let bin = '';
          for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
          VS.live.ws.send(JSON.stringify({ type: 'input_audio_buffer.append', audio: btoa(bin) }));
        };
        source.connect(node);
        node.connect(ctx.destination);
        return true;
      }
      async function startLive() {
        if (live) return;
        await refreshSpeechInfo();
        const offer = $('liveOffer');
        const role = !speechInfo.asr_loaded ? 'asr' : (!speechInfo.tts_loaded ? 'tts' : null);
        if (role) {
          if (offer) {
            offer.style.display = '';
            offer.innerHTML = offerRow(role, role === 'asr'
              ? tr('Load the recogniser (Qwen3-ASR 0.6B, about 1.9 GB download, about 2.2 GB memory).')
              : tr('Load the voice (Qwen3-TTS 0.6B, about 2.5 GB download, about 3 GB memory).'));
          }
          toast(role === 'asr'
            ? tr('No recogniser is loaded on the server. Load one in Settings, Voice and alerts.')
            : tr("No voice is loaded on the server. Load one in Settings, Voice and alerts, or choose the computer's own voice there."));
          return;
        }
        if (offer) offer.style.display = 'none';
        setLive({ ws: null, stream: null, ctx: null, source: null, node: null, workletUrl: null, playerCtx: null, muted: false, state: '', userLive: '', userFinal: '', assistantLive: '', reconnects: 0, timer: 0, closed: false, heardSpeech: false, preRoll: 0, turnOpen: false });
        stopLiveSources();
        live.playerCtx = new (window.AudioContext || window.webkitAudioContext)();
        const ok = await startLiveCapture();
        if (!ok) { setLive(null); return; }
        setLiveState(tr('Listening…'));
        void openLiveSocket(false);
      }
      function stopLive() {
        if (!live) return;
        live.closed = true;
        clearTimeout(live.timer);
        try { if (live.ws) live.ws.close(); } catch { /* gone */ }
        try { if (live.stream) live.stream.getTracks().forEach((t) => t.stop()); } catch { /* gone */ }
        stopLiveSources();
        try { if (live.ctx) live.ctx.close(); } catch { /* gone */ }
        try { if (live.playerCtx) live.playerCtx.close(); } catch { /* gone */ }
        try { URL.revokeObjectURL(live.workletUrl); } catch { /* gone */ }
        setLive(null);
        setLiveState(tr('Conversation ended'));
        liveLevel(0);
      }
      window.fllmOpenLive = () => { switchSurface('live'); void startLive(); };
      window.fllmCloseLive = stopLive;
      const liveMuteBtn = $('btnLiveMute');
      if (liveMuteBtn) onceOn(liveMuteBtn, 'liveMute', 'click', () => {
        if (live) live.muted = !live.muted;
        liveMuteBtn.textContent = tr(live && live.muted ? 'Unmute' : 'Mute');
        if (live) setLiveState(tr(live.muted ? 'Muted' : 'Listening…'));
      });
      const liveIntBtn = $('btnLiveInterrupt');
      if (liveIntBtn) onceOn(liveIntBtn, 'liveInterrupt', 'click', () => {
        if (live && live.ws && live.ws.readyState === 1) {
          live.ws.send(JSON.stringify({ type: 'response.cancel' }));
          live.ws.send(JSON.stringify({ type: 'output_audio_buffer.clear' }));
        }
        stopLiveSources();
        setLiveState(tr('Listening…'));
      });
      const liveEndBtn = $('btnLiveEnd');
      if (liveEndBtn) onceOn(liveEndBtn, 'liveEnd', 'click', () => { stopLive(); switchSurface('chat'); });
      const liveSendBtn = $('btnLiveSend');
      const liveSend = () => {
        const box = $('liveText');
        const text = (box && box.value || '').trim();
        if (!text || !live || !live.ws || live.ws.readyState !== 1) return;
        live.ws.send(JSON.stringify({ type: 'conversation.item.create', item: { type: 'message', role: 'user', content: [{ type: 'input_text', text }] } }));
        live.ws.send(JSON.stringify({ type: 'response.create' }));
        box.value = '';
        appendLiveTurn(text, '');
      };
      if (liveSendBtn) onceOn(liveSendBtn, 'liveSend', 'click', liveSend);
      const liveText = $('liveText');
      if (liveText) onceOn(liveText, 'liveTextEnter', 'keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); liveSend(); } });

      // ---- notifications and sound ----
      function chime() {
        try {
          const ctx = new (window.AudioContext || window.webkitAudioContext)();
          [[880, 0], [1175, 0.14]].forEach(([hz, at]) => {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.value = hz;
            gain.gain.setValueAtTime(0.0001, ctx.currentTime + at);
            gain.gain.exponentialRampToValueAtTime(0.12, ctx.currentTime + at + 0.02);
            gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + at + 0.2);
            osc.connect(gain).connect(ctx.destination);
            osc.start(ctx.currentTime + at);
            osc.stop(ctx.currentTime + at + 0.22);
          });
          setTimeout(() => ctx.close(), 800);
        } catch { /* no audio available */ }
      }
      const canNotify = typeof Notification !== 'undefined';
      function askPermission() {
        if (!canNotify || Notification.permission !== 'default') return;
        settings.asked = true;
        save();
        try { Promise.resolve(Notification.requestPermission()).catch(() => {}); } catch { /* not allowed here */ }
      }
      function announce(body) {
        if (document.hasFocus() && !document.hidden) return;
        if (settings.sound) chime();
        if (settings.notify && canNotify && Notification.permission === 'granted') {
          try {
            const n = new Notification('fLLM', { body, tag: 'fllm-done' });
            n.onclick = () => { window.focus(); n.close(); };
          } catch { /* the system refused the notification */ }
        }
      }
      /** Calls `done(ms)` each time the stop state of a send button ends; the page marks a running answer with the class "stop". */
      function watchRun(buttonId, done) {
        const button = $(buttonId);
        let started = 0;
        new MutationObserver(() => {
          const busy = button.classList.contains('stop');
          if (busy && !started) {
            started = Date.now();
            if (settings.notify && !settings.asked) askPermission(); // the click that sent the message still counts as a gesture
          } else if (!busy && started) {
            const ms = Date.now() - started;
            started = 0;
            done(ms);
          }
        }).observe(button, { attributes: true, attributeFilter: ['class'] });
      }
      watchRun('btnSendChat', (ms) => {
        const t = currentThread();
        const last = t && pathOf(t).filter((n) => n.role === 'assistant').pop();
        const finished = last && last.finish && !last.error && last.content;
        if (finished && settings.auto) window.fllmSpeak(last.content);
        if (finished && ms >= 20000) announce(tr('Your answer is ready.'));
      });
    
      // ---- settings page: Voice and alerts ----
      const nav = $('settingsMenuNav');
      const content = document.querySelector('.settings-content-scroll');
      const row = (title, desc, control) =>
        `<div class="app-card-item"><div class="app-item-info"><div class="app-item-title">${title}</div>` +
        `<div class="app-item-desc">${desc}</div></div><div class="app-item-actions">${control}</div></div>`;
      const sw = (id) => `<label class="ui-switch"><input type="checkbox" id="${id}"><span class="ui-switch-track"></span></label>`;
      if (nav && content) {
        const button = document.createElement('button');
        button.className = 'settings-nav-btn';
        button.dataset.spane = 'voice';
        button.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><path d="M11 5 6 9H2v6h4l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/><path d="M19 5a10 10 0 0 1 0 14"/></svg><span>' + tr("Voice and alerts") + '</span>';
        const after = nav.querySelector('[data-spane="appearance"]');
        nav.insertBefore(button, after ? after.nextSibling : null);
        const pane = document.createElement('div');
        pane.className = 'settings-pane';
        pane.id = 'spane-voice';
        const dictationNote = () => speechInfo.asr_loaded
          ? tr("Dictation uses the recogniser on your server. The sound is sent to that server only, and nowhere else.")
          : tr("No recogniser is loaded on the server. Load one below, or dictation stays unavailable here.");
        const browserNote = Recognition
          ? tr("Dictation uses the speech recognition of your browser. Depending on the browser, the audio may be sent to the speech service of its maker; fLLM itself never receives or stores any audio.")
          : tr("Dictation is not available here: this browser, or the web view of the desktop app on this system, has no speech recognition, so the microphone button is hidden. Chrome, Edge and Safari have it.");
        pane.innerHTML =
          '<div class="app-card"><div class="app-card-title">' + tr("Dictation") + '</div>' +
          row(tr("Microphone"), dictationNote(), '<select id="selVoiceInput" class="ui-select"><option value="">' + tr("Default") + '</option></select>') +
          row(tr("Microphone button"), tr("Tap to start and stop, or hold to talk: releasing the button sends what was said."), `<select id="selDictationMode" class="ui-select"><option value="toggle">${tr("Tap")}</option><option value="hold">${tr("Hold")}</option></select>`) +
          row(tr("Language"), tr("Used for dictation, and for reading aloud when the voice does not set one."), `<select id="selVoiceLang" class="ui-select">${LANGUAGES.map(([v, n]) => `<option value="${v}">${tr(n)}</option>`).join('')}</select>`) +
          row(tr("Browser recognition"), browserNote, `<label class="ui-switch"><input type="checkbox" id="chkBrowserDictation"><span class="ui-switch-track"></span></label>`) +
          '<span id="voiceAsrOffer"></span>' +
          '</div>' +
          '<div class="app-card"><div class="app-card-title">' + tr("Reading aloud") + '</div>' +
          row(tr("Voice source"), tr("The server's own voice model, or this computer's voice. The computer's voice is used only when you choose it here."), `<select id="selVoiceSource" class="ui-select"><option value="server">${tr("Server voice")}</option><option value="system">${tr("Computer voice")}</option></select>`) +
          '<span id="voiceSystemRow"></span>' +
          '<span id="voiceServerRow"></span>' +
          row(tr("Speaker"), tr("Where the voice plays."), '<select id="selVoiceOutput" class="ui-select"><option value="">' + tr("Default") + '</option></select>') +
          row(tr("Speed"), '<span id="valVoiceRate"></span>', '<input type="range" id="rngVoiceRate" min="0.5" max="2" step="0.1">') +
          row(tr("Pitch"), '<span id="valVoicePitch"></span>', '<input type="range" id="rngVoicePitch" min="0.5" max="2" step="0.1">') +
          row(tr("Read answers automatically"), tr("Reads each finished answer aloud. The speaker button under an answer reads one answer."), sw('chkVoiceAuto')) +
          row(tr("Try it"), tr("Code and Markdown marks are left out when reading."), '<button class="btn btn-sm btn-secondary" id="btnVoiceTest">' + tr("Read a sample") + '</button>') +
          '</div>' +
          '<div class="app-card"><div class="app-card-title">' + tr("Alerts") + '</div>' +
          row(tr("System notification"), tr("When a long answer (over 20 seconds) finishes while this window is not in front."), sw('chkNotify')) +
          row(tr("Sound"), tr("A short tone at the same moment."), sw('chkNotifySound') + ' <button class="btn btn-sm btn-ghost" id="btnChimeTest">' + tr("Play") + '</button>') +
          '<div class="app-card-item"><div class="app-item-desc" id="notifyStatus"></div></div></div>';
        content.appendChild(pane);
        const $$ = (id) => pane.querySelector(`#${id}`);
        const fillVoices = () => {
          if (!synth) return;
          const sel = $$('selVoiceName');
          if (!sel) return;
          const list = synth.getVoices().slice().sort((a, b) => a.lang.localeCompare(b.lang) || a.name.localeCompare(b.name));
          sel.innerHTML = '<option value="">' + tr("Default") + '</option>' + list.map((v) => `<option value="${escapeHtml(v.voiceURI)}">${escapeHtml(v.name)} (${escapeHtml(v.lang)})</option>`).join('');
          sel.value = settings.voice;
        };
        const fillServerVoices = () => {
          const sel = $$('selVoiceServer');
          if (!sel) return;
          sel.innerHTML = '<option value="">' + tr("Default") + '</option>' + (speechInfo.voices || []).map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join('');
          sel.value = settings.serverVoice || '';
        };
        const fillSourceRows = () => {
          const sys = $$('voiceSystemRow');
          const srv = $$('voiceServerRow');
          if (settings.source === 'system') {
            if (sys) sys.innerHTML = row(tr("Voice"), synth ? tr("The voices come from your system or browser.") : tr("This browser cannot read aloud."), '<select id="selVoiceName" class="ui-select"><option value="">' + tr("Default") + '</option></select>');
            if (srv) srv.innerHTML = '';
            fillVoices();
            const sel = $$('selVoiceName');
            if (sel) sel.addEventListener('change', (e) => { settings.voice = e.target.value; save(); });
          } else {
            if (sys) sys.innerHTML = '';
            if (srv) srv.innerHTML = row(tr("Voice"), speechInfo.tts_loaded ? tr("The voices of the server's voice model.") : tr("No voice is loaded on the server yet."), '<select id="selVoiceServer" class="ui-select"><option value="">' + tr("Default") + '</option></select>') + (speechInfo.tts_loaded ? '' : offerRow('tts', tr("Load the voice (Qwen3-TTS 0.6B, about 2.5 GB download, about 3 GB memory).")));
            fillServerVoices();
            const sel = $$('selVoiceServer');
            if (sel) sel.addEventListener('change', (e) => { settings.serverVoice = e.target.value; save(); });
          }
          const offer = $$('voiceAsrOffer');
          if (offer) offer.innerHTML = speechInfo.asr_loaded ? '' : offerRow('asr', tr("Load the recogniser (Qwen3-ASR 0.6B, about 1.9 GB download, about 2.2 GB memory)."));
        };
        const fillDevices = async () => {
          if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
          try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const fill = (id, kind, current) => {
              const sel = $$(id);
              if (!sel) return;
              const list = devices.filter((d) => d.kind === kind);
              // The Default option is written here and only here; the pane's
              // static markup keeps one too, so before permissions are
              // granted (labels empty) the list is just Default, never a
              // duplicated or missing first entry.
              sel.innerHTML = '<option value="">' + tr("Default") + '</option>' + list.map((d, i) => `<option value="${escapeHtml(d.deviceId)}">${escapeHtml(d.label || (kind === 'audioinput' ? tr('Microphone') : tr('Speaker')) + ' ' + (i + 1))}</option>`).join('');
              sel.value = current || '';
            };
            fill('selVoiceInput', 'audioinput', settings.inputDevice);
            fill('selVoiceOutput', 'audiooutput', settings.outputDevice);
          } catch { /* no devices to list */ }
        };
        const notifyNote = () => {
          $$('notifyStatus').textContent = !canNotify ? tr('This browser has no system notifications.')
            : Notification.permission === 'denied' ? tr('Notifications are blocked for this page. Allow them in the browser or system settings.') : '';
        };
        const show = async () => {
          await refreshSpeechInfo();
          $$('selVoiceLang').value = settings.lang;
          $$('selVoiceSource').value = settings.source;
          $$('rngVoiceRate').value = settings.rate;
          $$('rngVoicePitch').value = settings.pitch;
          $$('valVoiceRate').textContent = `${Number(settings.rate).toFixed(1)}x`;
          $$('valVoicePitch').textContent = Number(settings.pitch).toFixed(1);
          $$('chkVoiceAuto').checked = settings.auto;
          $$('chkNotify').checked = settings.notify;
          $$('chkNotifySound').checked = settings.sound;
          $$('chkBrowserDictation').checked = !!settings.browserDictation;
          fillSourceRows();
          fillVoices();
          fillServerVoices();
          fillDevices();
          notifyNote();
          updateVoiceButtons();
        };
        window.showVoicePane = show;
        if (synth) synth.addEventListener('voiceschanged', fillVoices);
        $$('selVoiceLang').addEventListener('change', (e) => { settings.lang = e.target.value; save(); });
        $$('selVoiceSource').addEventListener('change', (e) => { settings.source = e.target.value; save(); fillSourceRows(); });
        $$('selVoiceInput').addEventListener('change', (e) => { settings.inputDevice = e.target.value; save(); });
        $$('selDictationMode').value = settings.dictationMode || 'toggle';
        $$('selDictationMode').addEventListener('change', (e) => { settings.dictationMode = e.target.value; save(); });
        $$('selVoiceOutput').addEventListener('change', (e) => { settings.outputDevice = e.target.value; save(); });
        $$('chkBrowserDictation').addEventListener('change', (e) => { settings.browserDictation = e.target.checked; save(); updateVoiceButtons(); });
        $$('rngVoiceRate').addEventListener('input', (e) => { settings.rate = Number(e.target.value); $$('valVoiceRate').textContent = `${settings.rate.toFixed(1)}x`; save(); });
        $$('rngVoicePitch').addEventListener('input', (e) => { settings.pitch = Number(e.target.value); $$('valVoicePitch').textContent = settings.pitch.toFixed(1); save(); });
        $$('chkVoiceAuto').addEventListener('change', (e) => { settings.auto = e.target.checked; save(); });
        $$('chkNotify').addEventListener('change', (e) => {
          settings.notify = e.target.checked;
          save();
          if (settings.notify) askPermission();
          setTimeout(notifyNote, 600);
        });
        $$('chkNotifySound').addEventListener('change', (e) => { settings.sound = e.target.checked; save(); });
        $$('btnChimeTest').addEventListener('click', chime);
        $$('btnVoiceTest').addEventListener('click', () => window.fllmSpeak(tr('This is how **fLLM** sounds. Code blocks are skipped, and so are `marks` and [links](https://example.com).')));
        button.addEventListener('click', show);
        show();
      }

      // ---- the welcome tour ----
      const tour = { step: 0, timer: 0 };
      const STEPS = ['Welcome to fLLM', 'Your computer', 'Pick a model', 'Three tips'];
      function tourBody() {
        if (tour.step === 0) {
          return '<p>' + tr('fLLM runs language models on your own computer, on the processor or on any graphics card. Your chats, files and models stay on this machine.') + '</p>' +
            '<p>' + tr('It is a chat and a model manager in one program, and it speaks the same API as the big services, so other tools can use it too.') + '</p>';
        }
        if (tour.step === 1) {
          if (state.hardware) {
            const usable = Number(state.modelsHub?.available_memory_bytes || 0);
            return `<p class="tour-box">${escapeHtml(describeComputer(state.hardware, state.modelsHub))}</p>` +
              `<p>${usable ? tr("This is the memory a model can use. Bigger models are smarter but need more memory and are slower; the Models page tells you which ones fit.") : tr("The Models page tells you which models fit.")}</p>`;
          }
          if (state.hardwareError) return `<p class="tour-box">${escapeHtml(describeComputer(null, null))}</p><p>${tr('You can still pick a model on the Models page.')}</p>`;
          return '<p>' + tr('Looking at your computer ...') + '</p>';
        }
        if (tour.step === 2) {
          const loaded = state.status?.model?.name;
          const byId = new Map((state.modelsHub?.catalog || []).map((e) => [e.id, e]));
          const names = (state.modelsHub?.recommended || []).map((id) => byId.get(id)?.display_name).filter(Boolean).slice(0, 4);
          return (loaded ? `<p>${escapeHtml(tr('A model is already loaded: {0}. You can start chatting, or look for another one.', loaded))}</p>`
            : '<p>' + tr('You need a model before the first answer. The Models page suggests ones that run well on this computer and downloads them with one click.') + '</p>') +
            (names.length ? `<p class="tour-box">${escapeHtml(tr('Suggested: {0}', names.map(escapeHtml).join(', ')))}</p>` : '') +
            '<p><button class="btn btn-secondary" id="tourOpenModels">' + tr('Open Models') + '</button></p>';
        }
        return '<ul class="tour-tips">' +
          `<li><strong>${escapeHtml(tr('Shortcuts.'))}</strong> ${escapeHtml(tr('Press {0} or ? to see all keys and change them. {1} searches, {2} starts a new chat.', shortcutLabel('shortcuts'), shortcutLabel('search'), shortcutLabel('newChat')))}</li>` +
          '<li><strong>' + escapeHtml(tr('Documents.')) + '</strong> ' + escapeHtml(tr('Attach a PDF, Word, Excel or text file with the plus button, or drop it into the chat, and ask about it.')) + '</li></ul>';
      }
      function renderTour() {
        clearTimeout(tour.timer);
        $('tourTitle').textContent = tr(STEPS[tour.step]);
        $('tourBody').innerHTML = tourBody();
        $('tourDots').innerHTML = STEPS.map((_, i) => `<span class="${i === tour.step ? 'on' : ''}"></span>`).join('');
        $('tourDots').setAttribute('role', 'img');
        $('tourDots').setAttribute('aria-label', tr('Step {0} of {1}', tour.step + 1, STEPS.length));
        $('tourBack').style.visibility = tour.step ? 'visible' : 'hidden';
        $('tourNext').textContent = tour.step === STEPS.length - 1 ? tr("Get started") : tr("Next");
        $('tourSkip').style.visibility = tour.step === STEPS.length - 1 ? 'hidden' : 'visible';
        const open = $('tourOpenModels');
        onceOn(open, 'tourOpen', 'click', () => { closeTour(); switchSurface('hub'); });
        if (tour.step === 1 && !state.hardware && !state.hardwareError) tour.timer = setTimeout(renderTour, 700);
      }
      function closeTour() { clearTimeout(tour.timer); $('tourModal').classList.remove('open'); }
      function openTour() {
        localStorage.setItem(TOUR_KEY, '1');
        tour.step = 0;
        if (!state.hardware && !state.hardwareError) refreshHub(); // the Models page code fetches the hardware; nothing is fetched twice
        renderTour();
        $('tourModal').classList.add('open');
      }
      onceOn($('tourNext'), 'tourNext', 'click', () => { if (tour.step >= STEPS.length - 1) closeTour(); else { tour.step++; renderTour(); } });
      onceOn($('tourBack'), 'tourBack', 'click', () => { if (tour.step) { tour.step--; renderTour(); } });
      onceOn($('tourSkip'), 'tourSkip', 'click', closeTour);
      onceOn($('tourModal'), 'tourModalDismiss', 'click', (e) => { if (e.target === $('tourModal')) closeTour(); });
      $('btnShowTour').addEventListener('click', () => { switchSurface('chat'); openTour(); });
      $('btnShowShortcuts').addEventListener('click', () => openShortcuts());
      // first start only: wait until the hardware is known (the Models code fetches it), then show the tour once
      setTimeout(() => {
        if (localStorage.getItem(TOUR_KEY)) return;
        if (state.threads.length) { localStorage.setItem(TOUR_KEY, '1'); return; } // an existing user does not need it
        if (!state.hardware && !state.hardwareError) refreshHub();
        let tries = 0;
        const wait = setInterval(() => {
          if (state.hardware || state.hardwareError || ++tries > 30) { clearInterval(wait); if (!localStorage.getItem(TOUR_KEY)) openTour(); }
        }, 500);
      }, 1500);

      // ---- quick entry (desktop app): the global hotkey asks the page for a new chat ----
      window.fllmQuickEntry = () => {
        window.fllmStopSpeaking();
        ['searchModal', 'helpModal', 'tourModal'].forEach((id) => $(id).classList.remove('open'));
        startNewChat();
        setTimeout(() => $('chatTextarea').focus(), 60);
      };
    }
function rebuild_voiceAndAlerts() {
  const _old = document.getElementById('spane-voice'); if (_old) _old.remove();
  const _btn = document.querySelector('.settings-nav-btn[data-spane="voice"]'); if (_btn) _btn.remove();
  build_voiceAndAlerts();
}
window.__fllmRebuildQueue = window.__fllmRebuildQueue || [];
window.__fllmRebuildQueue.push(rebuild_voiceAndAlerts);
build_voiceAndAlerts();

