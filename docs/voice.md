# Speaking with a model: dictation, reading aloud and the live conversation

The desktop app and the web Studio speak with the server's own speech
models. Nothing goes to a cloud service unless the person says so:

- **Listening** is Qwen3-ASR through `POST /v1/audio/transcriptions`
  (server flag `--asr-model`), reached from the microphone button of the
  composer and from the live conversation.
- **Speaking** is Qwen3-TTS through `POST /v1/audio/speech` (server flag
  `--tts-model`), streamed sentence by sentence so the first sound comes
  with the first sentence.
- **The live conversation** is `GET /v1/realtime` (needs both, or text
  only): listening, thinking, speaking, with a live transcript, mute,
  interruption by speaking, a text box beside it, and the conversation
  saved as a normal chat.

The server says what it has loaded. `GET /v1/models` entries and
`GET /api/studio/status` carry a `speech` object (`asr_loaded`,
`tts_loaded`, `tts_error`, `voices`, `languages`), and the model hub
lists the two small checkpoint offers with their download size and
memory. When a part is missing, the app and the page offer it with its
size and memory. Loading is two steps: the download runs on the
server's downloads queue (`POST /api/studio/models/pull`, with the
progress, pause and resume of the hub; a memory check on the server
comes first and refuses before anything downloads), then
`POST /api/studio/voice/load` (`{"role": "asr"}` or `{"role": "tts"}`)
restarts the server with the checkpoint beside the chat model. The old
server waits until the replacement has announced itself serving with
the speech flag; if it does not come up, the old server keeps running
and the answer names the reason. There is no silent fallback:
without a loaded voice, reading aloud says so and names the offer, and
the computer's own voice is used only when the person chose it in
Settings, Voice and alerts. Every voice request (transcription, speech, the realtime handshake,
the load flow) goes through the app's own request helper
(`api.rs`): a keyless client, the server key attached per
request only when the target is the configured server itself (scheme,
host and port of the base the app talks to now; `FLLM_API_KEY` first,
then the remembered key). A model download, GitHub, or any other host
never sees it, and a key changed in the settings takes effect for the
very next request. A locked server works from the voice features too.

## Desktop app

Microphone and speaker go through cpal (Apache-2.0, loaded through
the system audio library; on Linux that is ALSA: `libasound2t64` in the
deb's `Depends`, bundled in the AppImage, `alsa-lib` in AUR and nix, so
a machine without ALSA from the system still starts the app). Devices
are chosen in Settings, Voice and alerts (microphone, speaker, voice
source, server voice); an empty choice is the system's own default
device, opened in its default configuration (its rate, channel count
and sample format; the app converts to it). Capture is downmixed to
mono at any device rate from 8 to 192 kHz; microphone, echo reference
and the echo canceller (`fllm-audio`) all run at the microphone rate
(the reference is resampled from the speaker rate to it), then the
result is resampled to 16 kHz for the recogniser and to 24 kHz for the
live socket. Dictation runs as a tap toggle: a pause (1.4 s of
silence, the bundled Silero VAD plus the turn controller) commits the
piece spoken so far and the text grows in the composer while the
microphone stays open; the button ends it. As hold-to-talk (the
*Microphone button* setting) pressing the button opens the
microphone and releasing it sends everything recorded while held, even
a quiet or very short word the speech detection never confirmed. The
composer shows the level while it listens, and recognised text lands
in the box in speech order with its spacing. Reading aloud holds the
streamed sound back until the buffer covers the sentence at the speed the
server produces it, so a slow server gives a later start and no gaps, with
pause in the middle of a word, resume and stop (silent within one
callback, the queue is cleared, no thread is joined on the window
thread); the speed slider maps to the server's `speed`. Shortcuts:
`Mod+Shift+D` dictates, `Alt+4` opens the live conversation. On macOS
the app bundle carries `NSMicrophoneUsageDescription` and the
audio-input entitlement, or the system refuses the microphone.

## Web Studio

The same features over `getUserMedia` and an AudioWorklet, which need a
secure context (HTTPS or localhost). The worklet is created at 16 kHz and the page sends 16 kHz WAV
to the server. The worklet module is served by the server itself
(`/studio/voice-worklet.js`) and the page policy allows it with
`script-src 'self'`. A worklet that fails is shown as an error and the
microphone is closed, never left open in silence.
Automatic end of speech is a level gate in the page, relative to the noise
of this microphone: a pause of 1.4 s commits the piece (one cut in the
middle of the silence, every sample in exactly one piece; the text so far
goes along as context) and the microphone stays open,
as in the app; hold-to-talk sends everything recorded while the
button was held, and a piece without speech is not sent, and when the server
finds no speech in one (a click, a cough) nothing is said. Dictation
answers are inserted in speech order even when a short piece is
recognised faster. Reading aloud follows the same rule as the app: it
starts when the buffer covers the sentence at the measured speed, and at
the end of the stream at the latest. It plays PCM at the header's rate
(24 kHz), pause holds mid-word by suspending the audio context, and
stop, pause, mute, interrupt and end keep working after a language
load because the speaking and conversation state lives for the life
of the page and the handlers always call the current build. The live
microphone sends silence until the server reports the end of speech,
so its 500 ms silence window ends the turn at once. The live conversation plays
the `delta` sound of `response.output_audio.delta`, stops scheduled
sources on interrupt and on the server's cleared event, makes exactly
one transcript turn per answer (an interrupted answer keeps the question
and what was said of it), and replays the finished turns after
a reconnect. A permanent refusal (wrong key, missing recogniser)
ends the session with its reason instead of retrying for ever: the
event handler sets the flag the socket close reads. The chosen
speaker (`outputDevice`) is used through `setSinkId` where the
browser offers it. The
browser's own speech recognition runs only when the person switches it on in
Settings, Voice and alerts, with its privacy note beside the switch
(the browser may send the audio to its maker's speech service; fLLM
itself never receives or stores it).

## Failures, stated plainly

Permission denied, no microphone, a device pulled out while talking
and a Bluetooth headset switching mid-conversation all end the run
with the reason shown; nothing crashes and nothing is left half-open.
Sample rates from 8 to 192 kHz and mono or stereo devices are accepted
and refused by name outside that range. Buffers are bounded (pre-roll,
one echo block, one second of reference), so an hour of silence holds
the same memory it started with.

## Latency: end of speech to first sound

Measured on the build machine against a real server (chat
Qwen3-0.6B, Qwen3-ASR-0.6B beside it, Qwen3-TTS-12Hz-0.6B-CustomVoice),
through the window itself (`tests/voice_e2e.rs`, fake devices in the
App, speech made by the server's own voice and recognised through the
composer and through the live socket):

| Leg | Time | Notes |
| --- | --- | --- |
| Dictation through the window (English sentence) | exact text in the composer | word error rate 0.00; direct transcription of the same recording also 0.00 |
| Dictation through the window (German sentence) | "faulen" heard as "Fauen" | WER 0.18 through the window, 0.09 direct; first and last words survive in both |
| Live conversation: spoken sentence to answer text | user transcript exact; rendered answer recognised again at WER 0.03 | 739,200 samples rendered by the player |
| First sentence synthesis (English) | 10.0 s wall for 1.9 s of sound | CPU-only talker+predictor+codec; the floor table in [tts.md](tts.md) names why |
| Second sentence (German, longer) | 15.7 s wall for 5.6 s of sound | same path, warmed by the first |

On this CPU-only host the voice is slower than speech (8.64 s of sound take
50 to 80 s), so reading aloud starts late and then plays without a gap, and a
live answer takes most of a minute to begin. What a faster processor or a
smaller `--tts-quant` profile buys is in [tts.md](tts.md); the client adds
resampling and playback only.

## What is proven where

- `desktop/native/src/voice/` (unit tests): downmix, resampling across
  8-192 kHz joining the one-shot result, a silent hour growing
  nothing, the first chunk of a turn appearing once sample by sample,
  a pause committing a piece while the microphone stays open,
  hold-to-talk sending everything recorded, echo return loss of the
  synthetic rooms at every rate pair (16/44.1/48 kHz each side),
  interrupt clearing the queue with the player kept, stop silent
  within 50 ms with 10 s queued, pause holding the player mid-word,
  transcript deltas appending, one turn per answer.
- `desktop/native/tests/voice.rs` and `voice_e2e.rs`: the composer
  receiving dictated text, the missing-recogniser and missing-voice
  refusals with their offers, the live page drawing its state and
  saving a normal chat, and (against a real server) server-made
  German and English speech through the window dictation and the live
  conversation, word error rates in the latency table above. The
  dictation leg ends as soon as four words have arrived, so it does
  not prove that both dictated pieces land in the box.
- `rust/engine/src/webui/tests/`: the page starts clean with the live
  pane and the voice controls; the i18n suites hold every new string
  in ten languages. The live event translation runs in node
  (`liveEventActions`, the pure core of the page's handler): the
  `delta` field is played, one answer makes one turn across both
  done events, a permanent refusal is fatal, the cleared event stops
  the sources (`voice.test.js`).
- The page in Chromium with its real AudioWorklet and a simulated
  microphone that plays two human German recordings (FLEURS), against a
  real server: tap dictation of both sentences with a pause and
  hold-to-talk of one give every word, none missing, none doubled; the live
  conversation understands the sentence, answers with sound, and Interrupt
  stops the sound at once with no further piece. Reading aloud: 8.64 s of
  sound without a gap longer than 50 ms, Pause holds, Stop is silent.
- The engine's own ASR/TTS/realtime suites cover the server legs
  ([audio.md](audio.md), [tts.md](tts.md)).

Not proven here: a real microphone or speaker (no audio device exists on
the build host; the simulated device feeds recorded speech through the same
code) and the device behaviour on Windows and macOS, where the code is
compiled and its tests run, without sound hardware.
