# Audio: the `fllm-audio` crate (front end, codec, VAD, echo, Realtime protocol)

`rust/audio` (package `fllm-audio`, Apache-2.0) is a separate workspace member so audio work builds and tests without the engine crate. It does **not** depend on `fllm-engine`. The engine serves the WebSocket route described below; there is no microphone/speaker code and no engine-side ASR/TTS implementation wired in yet. What the engine does today is unchanged and stated plainly in [`docs/vision-audio.md`](vision-audio.md): a WAV/log-mel frontend, transcription routes answering 501, and `/v1/models` reporting `audio: false`.

## What exists

| Module | Contents | Verified against |
| --- | --- | --- |
| `wav` | WAV and raw PCM in/out (8/16/24-bit integer, float32), mono downmix, mono out; unsupported formats are errors | round-trip unit tests |
| `resample` | Kaiser-sinc streaming resampler between 8/16/24/48 kHz (band-limited, not linear); chunked feeds join the one-shot result | sine tests at every rate pair; 6 kHz tone cut on 16->8 kHz downsampling |
| `g711` | G.711 mu-law and A-law encode/decode | byte-identical to FFmpeg `pcm_mulaw`/`pcm_alaw` on a test ramp (in-tree test) |
| `mel` | Log-mel front ends for Whisper (80 bins) and Qwen3-ASR (128 bins): Slaney filters, FFT (mixed-radix for 400 points), reflect centering, log10 + clamp + `(x+4)/4`; streaming form included | transformers `WhisperFeatureExtractor` and `Qwen3ASRFeatureExtractor`: max difference 2.5e-5 on speech-like signals (both paths use reflect framing; the torch path's zero-padded edge frames differ slightly, see the module docs) |
| `codec` | Qwen3-TTS 12 Hz speech codec (Tokenizer-12Hz): codes at 12.5 frames/s to 24 kHz waveform and back, FP32 on CPU, multithreaded, streaming decode with carried state | reference `QwenLM/Qwen3-TTS` code: tiny random model decode/encode agreement, real-weights decode relative error at most 1e-3 (see below) |
| `vad` | Silero VAD (16 kHz) reimplemented natively from the MIT upstream ONNX graph - no ONNX runtime; plus a pure `TurnController` state machine | onnxruntime frame-by-frame probabilities: max difference under 1e-3 (asserted in tests) |
| `aec` | Partitioned-block FDAF echo canceller (own implementation) | synthetic echo tests (see below) |
| `realtime` | OpenAI Realtime event types and a pure session state machine over `SpeechToText` / `LanguageModel` / `TextToSpeech` streaming traits with cancellation | scripted event tests (test doubles live in the tests only) |

### Codec numbers

Measured with the reference Python code (torch CPU + transformers 4.57.3) and this crate in release mode:

- Tiny random model (committed fixture, shrunk config): decode matches the reference waveform; encode matches the reference codes exactly; streaming decode joins the one-shot result.
- Real weights (`Qwen/Qwen3-TTS-Tokenizer-12Hz`, Apache-2.0, 0.68 GB, loaded from the Hub file at test time, not shipped): decode of fixed random codes matches the reference with relative error at most 1e-3 (test asserts it). Encode of a public-domain LibriSpeech clip (LibriSpeech test-clean, CC BY 4.0 dataset; clip not stored in the repo): all 704 codes identical to the reference.
- Public recording used for the encode check: LibriSpeech test-clean first utterance ("CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS"), from the `openslr/librispeech_asr` dataset (CC BY 4.0). It is not committed to the repository.

### Echo numbers

Synthetic echo (800-sample delay at 16 kHz, exponential room response, both sides speaking in the second half): far-end echo reduction after convergence is 29.0 dB measured by `examples/aec_erle` on the same case the external `aec3` example was run against. The `aec3` crate (MIT OR BSD-3-Clause over WebRTC-derived code, a Rust port of WebRTC AEC3) was evaluated: its `file_to_file` example does not build in this container (missing system ALSA library), and its graph/pipeline API (10 ms frames, band-split nodes) is a heavier integration than this crate's 8 ms block FDAF. Decision: ship the in-tree FDAF as the default; `aec3` remains the named upgrade path for the desktop app where a full WebRTC-style chain (with noise suppression and gain control) may be wanted. See `THIRD_PARTY.md`.

## The Realtime state machine and guess-early turns

`realtime` implements the current (GA) OpenAI Realtime event subset:
`session.create`d/updated with `type`, `output_modalities` and nested
`audio.input.format`/`audio.output.format` format objects (`audio/pcm`,
`audio/pcmu`, `audio/pcma`), `input_audio_buffer.append/commit/clear` and
server-VAD `speech_started/speech_stopped`, `output_audio_buffer.clear`/
`cleared`, conversation item add/done/created/deleted/truncated,
transcription completed, `response.create/cancel`, `response.created/
done`, `response.output_item.added/done`, `response.content_part.added/
done`, `response.output_audio.delta/done`,
`response.output_audio_transcript.delta/done`, `response.output_text.delta`,
function-call argument deltas, and structured `error` events. Every event
carries a unique `event_id`; response-scoped events carry `response_id`,
`output_index` and `content_index`. Input also accepts the old beta
session shape (flat `input_audio_format` strings, top-level
`turn_detection`, `modalities`) when unambiguous; `response.truncate`
exists in neither form and is rejected, as are unknown event types.
`scripts/verify_realtime_events.py` validates samples of every emitted
kind against the official client library's pydantic models
(`rust/audio/tests/fixtures/realtime_event_samples.jsonl`).

The machine never blocks: it *starts jobs* on the `SpeechToText`,
`LanguageModel` and `TextToSpeech` trait objects and receives their
pieces back through `deliver_*` calls tagged with job ids. Late pieces of
cancelled jobs are ignored (counted in `SessionStats`). Reply text is cut
into speakable pieces at clause ends; the first audio goes out as soon as
the first piece is synthesized. The `vad::TurnController` drives speech
start, pause start, turn end and barge-in (backchannels do not interrupt);
on interruption the jobs are cancelled, `output_audio_buffer.cleared` is
emitted, and the item is truncated in history to what was played.

Guess-early (project rule "guess cheaply, check exactly"): at the first
short pause (`speculative_pause_ms`, default 200 ms) the session may start
a speculative turn on the partial transcript. LLM and TTS run as jobs,
but everything is held back: no client events, no history entries. If
speech resumes, or the confirmed transcript differs from the speculation
key, the jobs are cancelled through their tokens and leave no trace. Only
an unchanged confirmed transcript releases whatever is ready (the rest
streams normally). The switch is `SessionConfig.speculative_turns`
(default on); `SessionStats` counts started/released/cancelled
speculations and late pieces. Scripted tests on a simulated clock cover
release on match, cancel on resume, cancel on changed transcript,
function calls through the guess, interruption mid-generation and
mid-playback, a late piece after cancel, two quick turns, manual commit
mode, truncation to the played prefix and wire JSON round-trips.

## Latency budget: end of speech to first sound

Floor = work / sustained ceiling of this machine (Core Ultra 5 235U,
measured: FP32 matmul 118 GFLOP/s at 1 thread, 166 at 4, 243 at 8;
read bandwidth 8.8 / 24.3 / 19.9 GB/s at 1/4/8 threads). "Waiting by
design" is not compute.

| Stage | Floor | Measured | Waiting by design |
| --- | --- | --- | --- |
| VAD frame (512 @16k) | ~0.2 ms | incl. in tests | 0 |
| End-of-turn silence wait | 0 | 0 | 0.5 s default (configurable); speculation overlaps LLM/TTS |
| ASR finalise | - | - | engine trait, no number yet |
| LLM first clause | - | - | overlapped by speculation when partial unchanged |
| Codec decode, one-shot steady | 0.37 s per s audio (4T), 0.26 (8T) | see table below | 0 |
| Codec decode, streaming 1 frame (80 ms) | 30 ms compute (4T) | RTF 1.11-1.13 (4T), first chunk 90-112 ms | one frame of audio (80 ms) must exist |

### Codec decoder floor and measured speed

Counted work for real weights: **62.0 GFLOP per second of output audio**
(4.96 GFLOP per 80 ms code frame; tower residual convs 94 percent,
upsample 2.3 percent, head conv 1.8 percent, transformer 1.2 percent,
quantizer 0.1 percent). At the sustained ceilings above the compute
floor is 42 ms per frame at 1 thread (RTF 0.53), 30 ms at 4 threads
(RTF 0.37) and 20 ms at 8 threads (RTF 0.26). Weights are packed once
into 16-channel panels at load; the tower runs time-major with packed
GEMM kernels (AVX2+FMA 6x16 tiles on x86_64, NEON on aarch64, scalar
fallback), weight-stationary over 36-row chunks, history outputs
skipped in streaming, one persistent thread pool per thread count.

Two alternating rounds on this machine (load 2 to 17, other agents
sharing it; `codec_rtf` with the corrected `STREAM_FRAMES` handling,
PyTorch reference in the same rounds):

| Threads | Floor RTF | Measured RTF one-shot (first / second alternating run) | PyTorch RTF (first / second alternating run) |
| --- | --- | --- | --- |
| 1 | 0.53 | 1.57 / 0.97 | 1.03 / 0.95 |
| 2 | 0.44 | 0.76 / 0.67 | - |
| 4 | 0.37 | 0.70 / 0.68 | 0.64 / 0.57 |
| 8 | 0.26 | 0.49 / 0.49 | 0.46 / 0.46 |

Streaming (frames per `push` call after the first; first call always
one frame), RTF first / second alternating run:

| Threads | 1 frame | 2 frames | 4 frames | 8 frames |
| --- | --- | --- | --- | --- |
| 1 | 1.17 / 1.20 | 1.87 / 1.09 | 1.00 / 0.91 | 1.06 / 0.98 |
| 4 | 1.11 / 1.13 | 0.95 / 0.93 | 0.78 / 0.81 | 0.72 / 0.73 |
| 8 | 0.89 / 1.00 | 0.68 / 0.88 | 0.51 / 0.59 | 0.53 / 0.50 |

First chunk (one frame): 84-122 ms at 4/8 threads, 90-142 ms at
1 thread (weights already packed at load). The remaining streaming
gap to the floor is per-call fixed cost, not per-frame work: at
1 frame per call the measured 85-90 ms per frame (quiet windows) is
about 30 ms compute floor plus fixed cost in the many small stage
calls (history updates, bias fills, pool wakeups, allocations) and
load noise. Feeding 4-8 frames per call after the first keeps the
first sound at one frame of latency and brings steady streaming to
the one-shot numbers. Exactness is unchanged (relative error at most
1e-3 against the reference; encode 704/704 codes; streaming joins
one-shot).

Per-stage profile (`FLLM_AUDIO_PROFILE=1`, streaming 1 frame, 4
threads, per call; before this round tower dominated at 74-142 ms
with the transformer at 20-34 ms): after this round a profiled run
at load 14 gave tower 72-123 ms, transformer 14-32 ms, upsample
8-10 ms, final 1-5 ms, quantizer 1-2 ms, pre-conv 1 ms (noisy under
load; the ordering is unchanged, the tower is still the gap).

## The server route: `GET /v1/realtime`

The engine serves the OpenAI Realtime protocol over one WebSocket per
conversation (`rust/engine/src/server/api/realtime.rs`). The pure session
machine above owns turns, barge-in, truncation and guess-early; the route
owns the socket, authentication, session limits, ping/idle handling,
backpressure, clean close at server shutdown, and latency metrics
(`fllm_realtime_latency_token_seconds`, `_sound_seconds`, `_e2e_seconds`
histograms plus session/turn/interruption counters on `/metrics`).

No event is dropped silently. Queues apply backpressure to the producers;
the actor never waits for the socket, client messages are handled ahead
of worker output, and on interruption queued-but-unsent audio of the
interrupted response is removed before `output_audio_buffer.cleared`.
A client that stops reading is closed once one send blocks longer than
`--realtime-write-timeout` (default 10 s) and its session slot frees.
Sessions end with a Close frame naming the reason (idle timeout, server
ending, client too slow, message too large).

The language model runs on the engine's own scheduler: each turn renders
the session history with the model's chat template and submits to the same
worker queue and admission semaphore as chat completions. Sessions share
the prefix cache like chat completions; a client `cache_salt` (session
field, same rule as chat completions) isolates one session's blocks. The
second turn's prompt extends the first, so the prefix cache reuses all but
the new tail (the route test `text_session_two_turns_and_prefix_reuse`
asserts the cached tokens of the second turn).
Instructions, tools and tool results, `temperature` and
`max_output_tokens` from the session config are honoured.

Charging: every answer (including a released guess) passes the key's
rate limiter at admission (`--rate-limit` requests per minute) and is
charged its prompt and generated tokens to the key and counted once. A
guess that is thrown away never appears as a user request and is not
charged; it still costs computing time. A released guess is charged once
at release, including the tokens generated so far; later tokens charge as
they are generated.

A long conversation keeps working: when the rendered prompt would exceed
the context, the oldest items are dropped (tool call and result together;
`truncation: "disabled"` makes an over-context prompt an error,
`{"retention_ratio": r}` keeps the newest r of the budget). The stored
history is trimmed to the items the model actually saw. `response.done` carries the final output
items and token usage (with cached tokens). A cancelled answer ends
`cancelled` (reason `client_cancelled` or `turn_detected`) and a length
cut ends `incomplete` (reason `max_output_tokens`); both close their
output items as `incomplete`.

Sound does not work on this route yet. No recogniser or voice is
registered in the server binary, so a session that asks for sound gets a
clear `error` event; text-only sessions (`output_modalities: ["text"]`)
work completely with any text model. The plug-in surface
(`AppState::register_voice` with `VoiceWorker` factories, in
`rust/engine/src/server/api/realtime.rs`) is exercised by test doubles
only. A worker returns from `start_*` at once and works on a thread of
its own; a job whose thread ends without a result ends with an error.
Client messages keep their order: a `commit` or `session.update` sent
behind a long append applies after all of its sound, and only
`response.cancel` and `output_audio_buffer.clear` overtake it.
`response.create` sent together with a `commit` (push to talk) starts
the answer when the text of that turn is there. There are no `--asr-model` / `--tts-model` flags.
`serve` accepts `--realtime-max-sessions` (default 8),
`--realtime-idle-timeout` (default 300 s) and `--realtime-write-timeout`
(default 10 s).

Authentication is the server's usual one, plus the browser form: browsers
cannot set `Authorization` on a WebSocket, so on `GET /v1/realtime` with
an upgrade header the key may ride in the `Sec-WebSocket-Protocol` header
as `openai-insecure-api-key.<key>` (the header form
`Authorization: Bearer <key>` / `x-api-key` works as everywhere else).
The server answers with the protocol `realtime` only when the client
offered it, never with the key form.
Cross-origin browser connects need the origin in `--cors-origins`, like
every other route; a page this server itself serves (Origin equal to
Host, addressed by localhost or an IP) always works.

### Supported events and fields

Client events: `session.update`, `input_audio_buffer.append`,
`input_audio_buffer.commit`, `input_audio_buffer.clear`,
`output_audio_buffer.clear`, `response.create` (with `response`:
`instructions`, `output_modalities`, `max_output_tokens`, `tools`,
`tool_choice` including the flat named-function form, `input`,
`conversation: "none"`, `audio.output` voice/format fields are parsed and
the output format follows the session), `response.cancel`,
`conversation.item.create`, `conversation.item.delete`,
`conversation.item.truncate`, `conversation.item.retrieve`.
Refused with an `error` event: `response.truncate` (not in the API) and
any unknown event type. Error events carry the causing client message's
id in `error.event_id`.

Session fields: `type`, `model`, `output_modalities`, `instructions`,
`voice`, `audio` (input/output format, turn detection, transcription
model), `input_audio_format` / `output_audio_format` (old form),
`input_audio_transcription_model` (old form), `turn_detection` (old
form), `tools`, `tool_choice`, `temperature`, `max_output_tokens`,
`truncation`. Extensions: `cache_salt`, `speculative_turns`,
`speculative_pause_ms`. Refused with an `error` event (never silently
ignored): unknown fields, wrong-typed values, unsupported modalities,
formats, tool types, MCP tools, `prompt`, `reasoning`, `tracing`,
`include`, `parallel_tool_calls`, `audio.input.noise_reduction`,
`turn_detection.idle_timeout_ms` / `eagerness`, and
`truncation.token_limits.post_instructions`.

### Example client (official `openai` package)

```python
import asyncio
from openai import AsyncOpenAI

async def main() -> None:
    client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="fllm-test")
    async with client.realtime.connect(model="tiny") as conn:
        await conn.session.update(session={
            "type": "realtime", "model": "tiny",
            "output_modalities": ["text"], "max_output_tokens": 64,
            "instructions": "Answer in at most five words.",
        })
        await conn.conversation.item.create(item={
            "id": "u1", "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Say hello."}],
        })
        await conn.response.create()
        async for event in conn:
            if event.type == "response.output_text.delta":
                print(event.delta, end="", flush=True)
            if event.type == "response.done":
                break

asyncio.run(main())
```

`scripts/test_realtime_official_client.py` runs this shape end to end
(text turns, tools accepted, cancel, two sessions at once, browser
subprotocol key, audio-error when no voice is registered) and validates
every server event against the client's pydantic union.
`scripts/verify_realtime_events.py` does the same for the crate's sample
events.

## What does not exist yet

- Sound on `/v1/realtime`: no recogniser or voice implementation is
  registered in the server binary yet (separate work). The route
  compiles and tests against scripted doubles that live only in tests,
  and answers sessions that ask for sound with a clear `error` event.
- Encoder streaming is exact for chunk multiples of the 1920-sample frame; arbitrary chunk boundaries follow the reference Mimi padding-cache behavior (documented in `codec`).
- Real-weights encode matches the reference codes exactly on the LibriSpeech clip (704/704).
- No microphone/speaker code (that is the desktop app's layer, `cpal`), no jitter buffer, no residual-echo suppressor in the AEC (filter output only, by design).
- The Qwen3-TTS *talker* (text -> codes) is not in this crate; only the codec (codes <-> waveform) is.
