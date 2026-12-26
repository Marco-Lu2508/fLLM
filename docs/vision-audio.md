# Images and video (and what is not there yet)

fLLM runs the vision tower of a multimodal model in Rust next to the language model. A model file
written by `fllm-rs convert` / `fllm-rs serve` from a Hugging Face checkpoint contains the tower
(tensors `v.hf.*`, metadata `fllm.vision.*`); `serve` finds it and enables image input, no second
file and no `--mmproj` needed.

Audio input runs on Qwen3-ASR checkpoints (`Qwen/Qwen3-ASR-0.6B` and the 1.7B size): the audio
tower (`rust/engine/src/asr/`) converts for `serve --model Qwen/Qwen3-ASR-0.6B` as well as from a
converted file or a llama.cpp mmproj, chat `input_audio` parts reach it through the same media
pipeline as images, and the transcription routes below answer with its transcripts. The Whisper
encoder in `vision/audio.rs` stays a documented stub with no weight loader. See "Audio" below
and [`docs/audio.md`](audio.md) for the separate `fllm-audio` crate.

## Supported models

| Family | Config `model_type` | Input | Verified (CPU, tiny random checkpoint against transformers) |
| --- | --- | --- | --- |
| Qwen2-VL | `qwen2_vl` | image, video | logits of every position, relative error 6e-7, same arg-max; served chat |
| Qwen2.5-VL | `qwen2_5_vl` | image, video | as above (window attention, SwiGLU tower, RMSNorm) |
| Qwen3-VL | `qwen3_vl`, `qwen3_vl_moe` (tower) | image, video (per-frame, time stamps) | as above (learned position embeddings, DeepStack, interleaved M-RoPE); the MoE text decoder is not part of this check |
| SmolVLM / Idefics3 | llama.cpp `mmproj` file (`--mmproj`) | image | migrated to the same interface; only unit tests and the type checker ran in this change (no test model offline) |

What "verified" means: `scripts/verify_multimodal.py` builds a tiny random checkpoint with
`transformers`, converts it with `fllm-rs convert`, and compares the logits of a prompt with a PNG
(and a four-frame clip) between transformers and the engine: relative error `max|a-b| / (max b -
min b)` below 2e-3 (measured 5e-7) and equal arg-max everywhere. Negative controls in the same script
make sure the result depends on the image, on the M-RoPE positions and, for Qwen3-VL, on the
DeepStack features. `--generate` also compares a greedy chat continuation served by the real server.
No real checkpoint was downloaded; real Qwen checkpoints are expected to behave the same but have not
been run here.

## Using it

```
fllm-rs convert Qwen2.5-VL-3B-Instruct/ qwen25vl.gguf --outtype f16   # tower included
fllm-rs serve --model qwen25vl.gguf --device cpu
```

Chat completions with an image (data URL; remote URLs only when a fetcher is installed, see below):

```
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen",
  "max_tokens": 64,
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
    {"type": "text", "text": "What is in this picture?"}]}]}'
```

Video, as an animated GIF/APNG (frames are sampled evenly, the frame rate comes from the frame delays)
or as a list of frames:

```
{"type": "video_url", "video_url": {"url": "data:image/gif;base64,R0lGOD..."}, "fps": 2}
{"type": "video", "video": ["data:image/png;base64,...", "data:image/png;base64,..."], "fps": 2}
```

Other front ends use the same pipeline: Anthropic `/v1/messages` image blocks (base64 or `url`),
the Responses API `input_image`, and Ollama `images` arrays (`/api/chat`, `/api/generate`).
`/v1/models` lists `capabilities` (`vision`, `video`, `audio`) and `modalities` so clients can
discover what the loaded model accepts. Real video containers (MP4, WebM) are not decoded: send an
animated GIF/APNG or the frames.

## How it works

1. The converter (`rust/checkpoint/src/vision_plan.rs`) copies the tower tensors under `v.hf.` in
   their Hugging Face layout (the Conv3d patch embedding is flattened to a matrix) and writes
   `fllm.vision.family`, `fllm.vision.config` (vision config, preprocessor configs, special token
   ids) and `fllm.rope.mrope_sections` / `fllm.rope.mrope_interleaved`. `FLLM_CONVERT_VISION=0` leaves
   the tower out. Vision tensors are never quantized by `--quant`.
2. `serve` builds a `MultimodalEncoder` (`rust/engine/src/vision.rs`) from the file. The server
   (`rust/engine/src/server/media.rs`) turns media parts into template placeholders, decodes and
   preprocesses (dynamic resolution `smart_resize`, bicubic resize, normalisation, patchify in
   merge-window order), runs the tower on blocking threads (`--vision-concurrency` at a time),
   expands the placeholders to the right number of tokens and hands the decoder the embeddings
   (`overrides`), the three-axis position ids and the DeepStack rows.
3. M-RoPE: the decoder reads `fllm.rope.mrope_sections`; for batches that contain a sequence with
   media the runtime passes per-row (time, height, width) ids (`RustDecoder::set_row_positions3`).
   Generated tokens continue at `index + delta`. The CPU path rotates each lane with the angle of its
   axis. The accelerator path calls the ordinary rope kernel three times with per-axis tables that
   rotate only the lanes of that axis, so no new kernel is needed.
4. DeepStack (Qwen3-VL): features of three tower layers are added to the hidden state after decoder
   layers 0, 1, 2 at the image token positions (`RustDecoder::set_row_deepstack`).

Sequences with media do not use the prefix cache (identical placeholder tokens would otherwise hit
the cache of another image), and CUDA graphs are skipped for steps that carry multimodal positions.

## Limits and switches

| Flag / variable | Default | Meaning |
| --- | --- | --- |
| `--no-vision` | off | ignore the tower stored in the model file (saves its memory) |
| `--max-image-pixels N`, `FLLM_MAX_IMAGE_PIXELS` | 1003520 | pixel budget per image / video frame handed to the tower; images are scaled down to fit |
| `--limit-mm-per-prompt N`, `FLLM_MAX_MEDIA_PER_PROMPT` | 4 | images and clips per prompt |
| `--vision-concurrency N`, `FLLM_VISION_CONCURRENCY` | 2 | images preprocessed and encoded at the same time (was 1); further requests wait |
| `FLLM_CONVERT_VISION=0` | unset | converter: do not copy the vision tower |
| `--mmproj FILE` | none | llama.cpp projector file (SmolVLM/Idefics3), as before |

Fixed limits: 9 MiB per image, 8192 x 8192 decoded pixels, 32 frames per clip, GIF/APNG up to
4096 frames read. Decoding formats: PNG, JPEG, GIF, WebP (still).

Remote image URLs: `vision::preprocess::resolve_image` accepts `http(s)` URLs only when a fetcher is
installed with `vision::preprocess::set_image_source` (trait `ImageSource`). The server's SSRF-safe
fetcher behind `--allow-remote-images` plugs in there; until it does, remote URLs are refused with a
message.

## Supported Vision & Audio Architectures

| Family | Config `model_type` | Input | Status |
| --- | --- | --- | --- |
| Qwen2-VL | `qwen2_vl` | image, video | Fully supported |
| Qwen2.5-VL | `qwen2_5_vl` | image, video | Fully supported |
| Qwen3-VL | `qwen3_vl`, `qwen3_vl_moe` | image, video | Fully supported (DeepStack, learned pos) |
| PaliGemma / PaliGemma 2 | `paligemma`, `paligemma2` | image | Fully supported (SigLIP + linear projector, prefix-LM mask) |
| Gemma 3 Vision | `gemma3`, `gemma3_vision` | image | Fully supported (SigLIP + 2D spatial pooling projector, bidirectional image attention) |
| Llama 4 / MLLaMA | `mllama`, `llama4` | image | AnyRes / pixel-shuffle downsampling supported |
| LLaVA / LLaVA-NeXT | `llava`, `llava_next` | image | AnyRes / tile slicing supported |
| Whisper | `whisper` | audio (WAV, PCM) | Not supported: no weight loader, no converter tower; frontend only (see below) |
| Qwen3-ASR | `qwen3_asr` | audio (chat parts, transcription routes) | Supported: tower in Rust, aliases `qwen3-asr:0.6b` / `qwen3-asr:1.7b`, mmproj `qwen3a` |

## Audio

Speech recognition runs on Qwen3-ASR (`Qwen/Qwen3-ASR-0.6B`, and the 1.7B size with the same code):

- The tower (`rust/engine/src/asr/encoder.rs`) is the upstream `Qwen3ASRAudioEncoder`: the mel
  stream is cut into 100-frame chunks, three stride-2 3x3 convolutions with GELU narrow it,
  `conv_out` plus per-chunk sinusoidal positions form the stream, pre-norm transformer layers
  attend inside 104-position windows, and `ln_post` with the `proj1 -> gelu -> proj2` projector
  maps to the decoder hidden size. Sizes come from the checkpoint `audio_config`, so both model
  sizes share the code. Weights load from the `v.hf.*` tensors of a converted file or from a
  llama.cpp mmproj (`clip.audio.projector_type == "qwen3a"` in the ggml-org file, token ids
  resolved from the model's own vocabulary). The text decoder is the ordinary Qwen3 path; the Rust `Linear`/`LayerNorm`
  kernels run the tower on CPU, and with `--features rust-gpu` its projections can move to the
  card through the same `Backend` operations the vision towers use.
- Containers decode to the tower's 16 kHz mono input in pure Rust (`rust/engine/src/asr/decode.rs`):
  WAV through `fllm-audio`; FLAC, MP3, OGG (Vorbis) and MP4/M4A (AAC/ALAC) through Symphonia
  (MPL-2.0, see `THIRD_PARTY.md`); Opus in OGG and in WebM/Matroska through the pure Rust
  `opus-decoder` crate (MIT OR Apache-2.0; symphonia 0.5 has no Opus decoder), verified against
  ffmpeg/libopus on the committed fixtures. Resampling covers any rate from 8 to 192 kHz with
  exact integer positions (no drift); unsupported containers are refused by name. Raw PCM16 is
  accepted only when the request or part content type declares it (`audio/pcm`, `audio/L16`),
  so an unknown file can never become invented speech. A damaged packet is skipped and counted;
  the rest of the file still decodes. Mel features come from `fllm-audio`'s
  `qwen3_asr_features`, not a second frontend.
- Long recordings are cut at VAD pauses (pieces tile the whole signal, cuts land mid-silence,
  so no word is lost or doubled at a boundary). `language` forces a language (German included)
  or the model detects one and the `language X<asr_text>` prefix is parsed off; `prompt` becomes
  the system context.
- `POST /v1/audio/transcriptions` accepts a multipart `file` (plus the historic JSON base64 and
  raw-body forms), `response_format` `json|text|srt|vtt|verbose_json`, `stream=true` events in
  the OpenAI shape (`transcript.text.delta`, ending `transcript.text.done` then `[DONE]`;
  pieces are prepared at most one ahead and decoded token by token, and a drain sends an
  error event instead of a cut done event),
  `language`, `prompt`, `temperature` and a token budget clamped to the context; streaming with
  other response formats is a clear 400. The model emits no timestamps of its own, so
  `srt`/`vtt`/`verbose_json` segment times are the VAD cut boundaries, segment ids are
  sequential, `avg_logprob` is the real mean when the runtime reports it (else null), and
  `compression_ratio`/`no_speech_prob` are null rather than invented; `timestamp_granularities`
  asking for `word` is a clear 400. Files are capped at 25 MiB; an empty file, a broken
  container and sound with no speech are 400s. A client that leaves stops the work (the cancel
  flag is a per-request parameter checked between chunks, convolutions, layers and tokens,
  and the generation wait selects on it from the first moment, queue wait included). Usage
  follows the current OpenAI reference (`{"type":"tokens","input_tokens","output_tokens",
  "total_tokens","input_token_details":{"audio_tokens","text_tokens"}}`), and streamed
  `logprobs` appear only with `include[]=logprobs`, then only for that delta's own tokens.
  A model without the tower
  answers 501 naming the missing tower. `POST /v1/audio/translations` answers 501: Qwen3-ASR is
  not trained to translate (measured 2026-12-26 on ten German clips with the language forced to English: four come out in English, six stay in German -- the model transcribes, it does not translate reliably), so the route
  does not promise a translation it cannot give.
- `/v1/models` reports `audio: true` (and the `audio` modality) exactly when the loaded model
  carries the Qwen3-ASR tower; chat `input_audio` parts reach the same tower through the media
  pipeline, so the flag and the behaviour agree.
- `RealtimeStt` (`rust/engine/src/asr/realtime_stt.rs`) implements
  `fllm_audio::realtime::SpeechToText` over the tower for the realtime session: each job
  transcribes its buffered utterance and reports incremental deltas as tokens arrive, stopping
  on the session cancel token.
- The Whisper encoder arithmetic (`vision/audio.rs`, `WhisperEncoder::encode`) is unchanged and
  still has no weight loader: `WhisperMultimodalEncoder::load` returns an error and the
  converter stores no whisper tower. Nothing above calls it.

The separate `fllm-audio` crate (`rust/audio/`, see [`docs/audio.md`](audio.md)) holds the
reusable audio front end, the Qwen3-TTS speech codec, VAD/turn control, echo handling and the
Realtime protocol state machine. The engine's transcription above uses its WAV, mel, resampler
and VAD; the realtime WebSocket route itself is not in the server yet.

## Known limits

* Accelerator (GPU) paths compile cleanly (L0) but execution was verified on the CPU.
* Window attention, learned-position interpolation and the tower run in f32 on the CPU.
* The text-only path is unchanged; requests without media parts never go through the media code.

## Qwen3-ASR floor budget, 10 s of audio (0.6B, CPU)

Counted work for the shipped shapes (1000 mel frames give 130 tower positions,
not 1300; the prompt is about 150 tokens, not 1340; 28 decoder layers, hidden
1024): the convolutions are 21.0 G multiply-adds, the transformer layers 23.0 G,
`conv_out` 0.9 G and the projector 0.2 G, together about 45 G MACs (90 GFLOP) in
the tower — not 451 G. At this machine's sustained FP32 ceilings (118 GFLOP/s at
1 thread, 166 at 4, 243 at 8) the tower floor is about 0.8 s (1 thread), 0.55 s
(4 threads) and 0.4 s (8 threads) per 10 s of audio, an RTF floor of about 0.05
at 4 threads. The decoder prefill over the ~150-token prompt floors at about
0.5 s of matmul at 4 threads with the quantized weights, and 50 output tokens
floor at roughly one weight pass per token (about 1.1 GB at F32, far less
quantized). The tower weights are 186 M parameters (746 MB at F32), read once per
recording, not per token, so the tower stays compute-bound while decoding is
read-bound.

Stage times (release `bench-asr`, mmproj Q8_0 tower, scripted decoder, best of
three runs; milliseconds per clip). The full HTTP path adds the decoder
prefill and token generation, which the alternating measurement below
covers end to end.

| threads | clip | wall (s) | RTF | vad | mel | conv1 | conv2 | conv3 | conv_out | attention | mlp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 s | 2.13 | 0.71 | 121 | 69 | 47 | 123 | 37 | 8 | 138 | 172 |
| 1 | 10 s | 4.15 | 0.42 | 497 | 382 | 180 | 393 | 95 | 18 | 299 | 360 |
| 1 | 25 s | 5.89 | 0.24 | 1106 | 594 | 330 | 711 | 250 | 46 | 635 | 843 |
| 4 | 3 s | 1.73 | 0.58 | 121 | 69 | 39 | 116 | 19 | 4 | 62 | 82 |
| 4 | 10 s | 2.46 | 0.25 | 392 | 220 | 79 | 262 | 60 | 10 | 137 | 173 |
| 4 | 25 s | 3.91 | 0.16 | 961 | 560 | 180 | 481 | 103 | 18 | 253 | 307 |
| 8 | 3 s | 1.37 | 0.46 | 114 | 64 | 27 | 48 | 10 | 2 | 19 | 31 |
| 8 | 10 s | 2.11 | 0.21 | 382 | 216 | 67 | 170 | 36 | 5 | 67 | 100 |
| 8 | 25 s | 3.65 | 0.15 | 979 | 540 | 155 | 400 | 94 | 16 | 165 | 249 |

The tower work (convs, attention, mlp, conv_out, projector) is about
0.65 s of the 10 s clip at 8 threads; VAD (0.38 s) and mel (0.22 s) run
single-threaded in the frontend and dominate the short-clip numbers.
End to end over HTTP (same machine, same clips, 8 threads, alternating
runs on 2026-12-26, Q8_0.gguf + Q8_0 mmproj against transformers bf16):
English 3.5 s clip fLLM 5.79 s (RTF 1.65) vs transformers 6.16 s
(RTF 1.76); English 14.2 s clip 20.99 s (1.48) vs 19.54 s (1.38);
English 5.0 s clip 6.56 s (1.31) vs 7.54 s (1.50); German 7.8 s clip
16.42 s (2.11) vs 12.04 s (1.54); German 9.3 s clip 16.21 s (1.74) vs
14.02 s (1.51); German 4.6 s clip 4.72 s (1.03) vs 5.48 s (1.19).
The server profile of the 14.2 s English clip shows where the rest
goes: prefill 0.33 s and tokens 1.36 s of decoder time on top of the
tower stages. Quantization of the decoder is not the gap: the same
clip through a Q4_K_M conversion took 20.61 s against Q8_0's 20.99 s.
An earlier measurement of the full server on the converted F32 file
(35 English clips from LibriSpeech test-clean totalling 242 s and 35
German slices totalling 251 s, 8 threads) took 703 s (RTF 2.90) and
801 s (RTF 3.19) against transformers (bf16, 8 torch threads) at 429 s
(RTF 1.77) and 409 s (RTF 1.63) on another day; those values are
superseded by the same-run measurement above.
Text agreement with the reference on the same clips: English word agreement
0.996 (34 of 35 transcripts identical), German 0.967 (18 of 35 identical,
the rest differing in single words); WER against the dataset references is
0.028 English and 0.114 German for this server, 0.029 and 0.113 for the
reference (the German references are machine transcripts, so both numbers
measure agreement with that transcript as much as recognition).
