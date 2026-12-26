# Images and video (and what is not there yet)

fLLM runs the vision tower of a multimodal model in Rust next to the language model. A model file
written by `fllm-rs convert` / `fllm-rs serve` from a Hugging Face checkpoint contains the tower
(tensors `v.hf.*`, metadata `fllm.vision.*`); `serve` finds it and enables image input, no second
file and no `--mmproj` needed.

Audio input is not implemented in the engine: the Whisper encoder has no weight loader (it
returns an error), the converter stores no whisper tower, and `/v1/models` never reports audio.
What does exist is a WAV/log-mel frontend and the 501 transcription routes; see "Audio" below
and [`docs/audio.md`](audio.md) for the separate `fllm-audio` crate.

## Supported models

| Family | Config `model_type` | Input | Verified (CPU, tiny random checkpoint against transformers) |
| --- | --- | --- | --- |
| Qwen2-VL | `qwen2_vl` | image, video | logits of every position, relative error 6e-7, same arg-max; served chat |
| Qwen2.5-VL | `qwen2_5_vl` | image, video | as above (window attention, SwiGLU tower, RMSNorm) |
| Qwen3-VL | `qwen3_vl`, `qwen3_vl_moe` (tower) | image, video (per-frame, time stamps) | as above (learned position embeddings, DeepStack, interleaved M-RoPE); the MoE text decoder is not part of this check |
| Qwen3.5 / Qwen3.6 | `qwen3_5`, `qwen3_5_moe` (tower) | image, video (per-frame, time stamps) | tiny random checkpoint, logits relative error 5e-6; real Qwen3.5-0.8B tower embeddings against transformers: rms 5e-4 of the embedding scale through the F16 mmproj (stage by stage: patch stage exact to 5e-6, blocks 0-4 within 5e-3, late blocks grow with their activation scale); greedy answers on 24 picture prompts plus video, two pictures, an earlier-turn picture, a very wide and a very small picture against the FP32 reference, every remaining difference at a token whose reference margin is below 0.1 |
| Qwen3.8-Flash-Next | `qwen4_exp` | image, video (per-frame, time stamps) | real tower weights only (the full model does not fit here): embeddings through the mmproj loader match the transformers tower (`Qwen4ExpVisionModel`, strict load) at rms 4e-5 of the embedding scale; no full-model logit check |
| SmolVLM / Idefics3 | llama.cpp `mmproj` file (`--mmproj`) | image | migrated to the same interface; only unit tests and the type checker ran in this change (no test model offline) |

What "verified" means: `scripts/verify_multimodal.py` builds a tiny random checkpoint with
`transformers`, converts it with `fllm-rs convert`, and compares the logits of a prompt with a PNG
(and a four-frame clip) between transformers and the engine: relative error `max|a-b| / (max b -
min b)` below 2e-3 (measured 5e-7 for the older families, 5e-6 for Qwen3.5) and equal arg-max
everywhere. Negative controls in the same script
make sure the result depends on the image, on the M-RoPE positions and, for Qwen3-VL, on the
DeepStack features. `--generate` also compares a greedy chat continuation served by the real server.
For Qwen3.5 a real checkpoint was downloaded: the tower embeddings of Qwen3.5-0.8B match
transformers to an rms of 5e-4 of the embedding scale through the F16 mmproj file. The
difference is not the F16 storage (BF16 weights in the normal range are stored in FP16
without a change) and not the patch stage, which is exact to 5e-6: blocks 0 to 4 stay
within 5e-3 and the late blocks grow with their activation scale (values up to about
2400), which is panel rounding accumulating, not a wrong stage. A position-table
transpose with the wrong stride hid behind the same symptom and is fixed. The converted
Q8_0 model answers picture questions sensibly on all routes below. Greedy text against
the FP32 reference was compared token by token under teacher forcing: each first differing
token has a reference margin below 0.1. The ten most likely first tokens of ten picture
prompts are within 0.05 to 0.30 of the FP32 reference in log-probability; transformers
in BF16 is 0.10 to 0.48 away from its own FP32 on the same prompts. Qwen3.8-Flash-Next is far too large for this
machine: only its tower weights were compared, through the mmproj loader, at rms 4e-5
of the embedding scale against `Qwen4ExpVisionModel` with a strict load.

## Using it

```
fllm-rs convert Qwen2.5-VL-3B-Instruct/ qwen25vl.gguf --outtype f16   # tower included
fllm-rs serve --model qwen25vl.gguf --device cpu
```

Qwen3.5/3.6 and Qwen3.8-Flash-Next work the same way, with the tower in the file or beside it:

```
fllm-rs convert Qwen/Qwen3.5-0.8B/ qwen35.gguf --outtype q8_0        # or keep the mmproj beside the text GGUF
fllm-rs serve --model qwen35.gguf --device cpu
fllm-rs serve --model Qwen3.5-0.8B-Q8_0.gguf --mmproj mmproj-F16.gguf --device cpu
```

With a llama.cpp `mmproj-*.gguf` of a `qwen3vl_merger` projector (Qwen3.5/3.6, Flash-Next) next to
the text model, `serve` finds it on its own when no `--mmproj` is given and the projection width
matches the language model. An mmproj file is never loaded as the text model.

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
5. The llama.cpp mmproj tower (`clip.projector_type = qwen3vl_merger`, tensors `v.blk.*`,
   `v.patch_embd.weight[.1]`, `v.position_embd.weight`, `mm.0`/`mm.2`) is read by
   `vision::mmproj_qwen` into the same tower arithmetic, so an HF folder, a converted file and an
   mmproj file give the same embeddings up to the stored precision.

Prompts with media take part in the prefix cache keyed by the pictures themselves: the chain root
mixes a hash of the media items (`scheduler::media_chain_root`), so the same picture reuses its
blocks and its recurrent-state checkpoint, a different picture never does, and a text prompt never
matches a media chain. Speculation stays on for media prompts (the verification pass recomputes
the same embeddings and positions). Media blocks stay out of the disk tier, whose files name
tokens, not pictures. CUDA graphs are skipped for steps that carry multimodal positions.

## Limits and switches

| Flag / variable | Default | Meaning |
| --- | --- | --- |
| `--no-vision` | off | ignore the tower stored in the model file (saves its memory) |
| `--max-image-pixels N`, `FLLM_MAX_IMAGE_PIXELS` | 1003520 | pixel budget per image / video frame handed to the tower; images are scaled down to fit |
| `--limit-mm-per-prompt N`, `FLLM_MAX_MEDIA_PER_PROMPT` | 4 | images and clips per prompt |
| `--vision-concurrency N`, `FLLM_VISION_CONCURRENCY` | 2 | images preprocessed and encoded at the same time (was 1); further requests wait |
| `FLLM_CONVERT_VISION=0` | unset | converter: do not copy the vision tower |
| `--mmproj FILE` | none | llama.cpp projector file (SigLIP/Idefics3, or `qwen3vl_merger` for Qwen3.5/3.6 and Flash-Next); without it, a matching `mmproj-*.gguf` beside the text model is used |

### Picture size, time and memory

Qwen3.5-0.8B Q8_0 with the F16 mmproj on four threads of an EPYC 9255, one token of answer, both servers with the same
pixel limit, median of three alternating runs:

| Picture | Picture and text tokens | llama.cpp wall / CPU | fLLM wall / CPU |
|---|---|---|---|
| 256x256 | 82 | 0.42 s / 1.6 s | 0.42 s / 1.8 s |
| 512x512 | 274 | 1.44 s / 5.7 s | 1.70 s / 6.3 s |
| 1024x1024 | 1042 | 7.45 s / 28.7 s | 8.61 s / 32.7 s |
| 1920x1080 | 2058 | 19.61 s / 75.6 s | 21.37 s / 79.5 s |

About a third of the difference at 1024x1024 is the text model reading the prompt, the rest is the tower. The
server peaks at 1.8 GB for a 1920x1080 picture and at 2.7 GB for 2560x1440 (limit of 4 million pixels, 0.46 GB of it before the
first picture).

`--max-image-pixels` decides how small text may be. With the default of 1 million pixels a 1920x1080 screenshot is
read correctly at 12 and 14 pixel text, but not at 10 pixels; a 2560x1440 screenshot needs 2 million pixels for
12 pixel text and 4 million for 10 pixel text. The time grows faster than the pixel count, because every patch
attends to every other one.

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
| Qwen3.5 / Qwen3.6 | `qwen3_5`, `qwen3_5_moe` | image, video | Fully supported (Qwen3-VL tower without DeepStack; HF folder, converted file or mmproj) |
| Qwen3.8-Flash-Next | `qwen4_exp` | image, video | Tower supported (HF folder or mmproj); the full model is too large for the test machine, so no end-to-end logit check yet |
| PaliGemma / PaliGemma 2 | `paligemma`, `paligemma2` | image | Fully supported (SigLIP + linear projector, prefix-LM mask) |
| Gemma 3 Vision | `gemma3`, `gemma3_vision` | image | Fully supported (SigLIP + 2D spatial pooling projector, bidirectional image attention) |
| Llama 4 / MLLaMA | `mllama`, `llama4` | image | AnyRes / pixel-shuffle downsampling supported |
| LLaVA / LLaVA-NeXT | `llava`, `llava_next` | image | AnyRes / tile slicing supported |
| Whisper | `whisper` | audio (WAV, PCM) | Not supported: no weight loader, no converter tower; frontend only (see below) |

## Audio

Speech recognition is not implemented in the engine, and nothing below must be read as a
working feature:

- The WAV/PCM reader (`rust/engine/src/vision/audio.rs`, `decode_wav`) and the 16 kHz log-mel
  frontend (`log_mel_spectrogram`, 80 or 128 Slaney bins, log10 scaling, Whisper dynamic range
  normalization) are real arithmetic and stay in use by the transcription routes below.
- The Whisper encoder arithmetic (`WhisperEncoder::encode`: Conv1D downsampling, sinusoidal
  positions, transformer layers) exists and is unit-tested with explicit weights, but
  `WhisperMultimodalEncoder::load` returns an error: no code reads encoder weights from a model
  file. The converter (`rust/checkpoint/src/vision_plan.rs`) therefore has no whisper family and
  stores no whisper tower. A file made by hand with that family fails to load with the error.
- `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` exist and decode the input
  (multipart form data, raw WAV bytes, or base64 data URLs, 25 MiB limit), then answer 501 with
  the "not implemented" message: there is no text decoder behind the frontend, and the routes
  never invent a transcript. Damaged input is a 400, readable input is the 501.
- `/v1/models` and the Web Studio status always report `"audio": false` and no `"audio"`
  modality, because no loaded encoder accepts audio.

The separate `fllm-audio` crate (`rust/audio/`, see [`docs/audio.md`](audio.md)) holds the
reusable audio front end, the Qwen3-TTS speech codec, VAD/turn control, echo handling and the
Realtime protocol state machine. It is not wired into the engine yet.

## Known limits

* Accelerator (GPU) paths compile cleanly (L0) but execution was verified on the CPU.
* Window attention, learned-position interpolation and the tower run in f32 on the CPU.
* The text-only path is unchanged; requests without media parts never go through the media code.
