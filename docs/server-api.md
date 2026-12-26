# HTTP API

`fllm-rs serve` exposes one router for decoder models and a smaller one for BERT encoders.
This page lists every route of the decoder and the encoder server. The OpenAI, Ollama and SGLang
routes are specified in detail below; the Anthropic, OpenAI Responses/Files/Batches, llama.cpp and TGI
routes are specified in [api-compat.md](api-compat.md). Field names and defaults come from
`rust/engine/src/server.rs`, `rust/engine/src/server/api/*.rs`, `rust/engine/src/encoder_server.rs`,
`rust/engine/src/extraction/server.rs` and `rust/engine/src/parameters.rs`.

- Getting started with curl: [getting-started.md](getting-started.md)
- Server flags and environment variables: [configuration.md](configuration.md)

Block diffusion models (Nemotron-Labs-Diffusion, SDAR; DiffusionGemma is refused at load with its reason) are
served on the same routes with no extra flag. Request fields: `diffusion_mode` (`autoregressive`, `diffusion`,
`self_speculation`; Nemotron only, and `autoregressive` is refused for SDAR), `diffusion_max_passes` (at least 1;
0 is refused), `diffusion_threshold`. Start options `--diffusion-mode`, `--diffusion-max-passes`,
`--diffusion-threshold` are the defaults under the request fields. The reply `timings`
object then carries `diffusion_passes`, `diffusion_committed_tokens` and `diffusion_tokens_per_pass`; streaming
sends finished blocks as they commit. Grammar and forced tools, logprobs (including the route spellings
`return_logprob`, `n_probs` and top-logprobs), tools, draft models, beam search, `n > 1` and `best_of`, and (in
diffusion modes) penalties, mirostat and DRY are refused with the reason naming the field; image input is
refused. Top-k and top-p are honoured per position. A request that exceeds its `timeout` answers 408. See
[diffusion-language-models.md](diffusion-language-models.md) for the full field table.

## Route overview

Decoder server (`serve --model …gguf`):

| Method | Path | Family | Purpose |
| --- | --- | --- | --- |
| GET | `/` | fLLM | Self-contained browser chat page (static, no build step); `HEAD /` answers for Ollama clients |
| GET | `/health` | fLLM | Liveness probe |
| GET | `/health_generate` | vLLM | Active 1-token generation probe |
| GET | `/metrics` | fLLM | Prometheus text metrics |
| GET | `/v1/models`, `/v1/models/{id}` | OpenAI | The loaded model id |
| POST | `/v1/completions` | OpenAI | Text completion |
| POST | `/v1/chat/completions` | OpenAI | Chat completion (tools, streaming, reasoning) |
| POST | `/v1/embeddings` | OpenAI | Embeddings |
| POST | `/v1/images/embeddings` | fLLM | Projected image tokens (diagnostic, needs `--mmproj`) |
| POST | `/v1/messages` | Anthropic | Messages API (streaming, tools, images, `thinking`) |
| POST | `/v1/messages/count_tokens` | Anthropic | Token count of the rendered prompt |
| POST | `/v1/responses` | OpenAI | Responses API |
| GET, DELETE | `/v1/responses/{id}` | OpenAI | Stored responses |
| GET, POST | `/v1/files` | OpenAI | List and upload files (`multipart/form-data`) |
| GET, DELETE | `/v1/files/{id}` | OpenAI | File metadata and deletion |
| GET | `/v1/files/{id}/content` | OpenAI | File content |
| GET, POST | `/v1/batches` | OpenAI | List and create batches (background execution) |
| GET | `/v1/batches/{id}` | OpenAI | Batch status |
| POST | `/v1/batches/{id}/cancel` | OpenAI | Cancel a batch |
| POST | `/v1/rerank`, `/rerank`, `/v1/score`, `/classify`, `/pooling` | vLLM/Cohere | Answer `501` on a decoder; only an encoder server implements them (see below) |
| POST | `/v1/systemone` | TypeSafe, llama.cpp | Typed questions to a decision model, see [Decision models](#decision-models) |
| POST | `/v1/extract` | fLLM | Schema extraction (entities, structures, relations, classifications) on a GLiNER2 span model, see [Extraction models](#extraction-models) |
| POST | `/api/embed`, `/api/embeddings` | Ollama | Embeddings (`/api/embeddings` shares the `/v1/embeddings` handler) |
| GET | `/api/tags` | Ollama | Model list |
| GET | `/api/version` | Ollama | Version string |
| POST | `/api/generate` | Ollama | Completion |
| POST | `/api/chat` | Ollama | Chat |
| POST | `/api/show` | Ollama | Model details |
| GET | `/api/ps` | Ollama | Loaded models |
| POST | `/api/pull` | Ollama | Answers `501` (one model per process; start the server with `--model`) |
| DELETE | `/api/delete` | Ollama | Answers `501` (the model is part of the running process) |
| POST | `/tokenize` | llama.cpp | Text → token ids (`with_pieces` supported) |
| POST | `/detokenize` | llama.cpp | Token ids → text |
| POST | `/completion` | llama.cpp | Completion |
| POST | `/infill` | llama.cpp | Fill-in-the-middle completion |
| POST | `/apply-template` | llama.cpp | Render the chat template |
| POST | `/embedding`, `/embeddings` | llama.cpp | Embeddings |
| GET | `/props` | llama.cpp | Server properties |
| GET | `/slots` | llama.cpp | Slot list |
| POST | `/generate` | SGLang | Completion |
| GET | `/get_model_info` | SGLang | Model info |
| GET | `/get_server_info` | SGLang | Server info |
| POST | `/generate_stream` | TGI | Streaming completion |
| GET | `/info` | TGI | Model info |
| POST | `/api/studio/mcp/call` | fLLM | Call a configured MCP server tool; the answer carries its media (see below) |
| GET | `/tool-media/{file}` | fLLM | One cached MCP media block, for the caller that stored it |
| POST | `/admin/exit` | fLLM | Stop the server after the reply (admin only) |

Request bodies up to 16 MiB are accepted (`/v1/files` has its own upload limit).

## MCP tool results with media

`POST /api/studio/mcp/call` with `{server, name, arguments}` calls one tool of a configured MCP
server (see `mcp.json` next to `studio.json`) and answers
`{content, is_error, media, cards}`:

- `content`: the text of the answer. A binary block is named by its route, for example
  `[image /tool-media/<sha256>.png]`; a block that was refused is noted with the reason
  (`[image not kept: ...]`) instead of a placeholder.
- `media`: one entry per kept block: `{kind, mime, bytes, width, height, url, sha256}`.
  `kind` is `image` for a checked picture and `file` for sound and other binary blocks.
  `url` is the route below.
- `cards`: one line per kept block for the card under the answer (for example
  `Picture (800 x 600, 12345 bytes)` or `Audio (44100 bytes)`).

Blocks are kept in the media cache (`<fllm_home>/tool-media/`, named by the SHA-256 of their
bytes, with an `index.json` that records which API key stored each entry). A block is kept only
when its claimed media type is on the allow list (PNG, JPEG, GIF, WebP pictures; WAV, MP3, Ogg,
Opus, FLAC, AAC, MP4 sound; PDF and generic binary files), its size is at most 9 MiB, its bytes
start like the claimed type, and, for a picture, its header dimensions are at most 8192 x 8192
pixels. At most four blocks per call are kept. The cache holds at most 256 MiB and drops entries
that were not used for 30 days, oldest first. Nothing a tool sends (a file name, a URI) becomes a
path, and no address a tool sends is ever fetched: binary blocks arrive as base64 only.

`GET /tool-media/<sha256>.<ext>` serves one cached block with its media type and a private,
immutable cache header. It answers the same API key rule as every other route, and only the
caller that stored the block can read it: another key (or a wrong extension, or a name that is
not a bare hash) gets `404`. The route is local-only, like the MCP call route: from another
machine it is refused even with a key, and so is a browser page of another origin.

A chat forwards pictures of a tool answer to a vision model as an `image_url` part with the
`/tool-media/...` route; the server resolves it from the cache before encoding. A model without
vision receives the tool text, which names each picture's route.

`POST /admin/exit` stops the server: it answers `{status: "exiting"}` and the process ends a
moment later, letting the reply finish. Like the other `/admin/*` routes it needs this machine
or an API key with the admin right. The engine-management MCP tool `fllm_stop` calls it after
its plan-and-confirm step.

Encoder server (`serve --model bge….gguf`, a BERT-style encoder): `/health`, `/metrics`,
`/v1/models`, `/v1/embeddings`, `/api/embed`, `/api/embeddings`, `/tokenize`, `/detokenize`,
`/v1/rerank`, `/rerank`, `/v1/score`, `/classify`, `/pooling`. Generation routes do not exist
there. The rerank, score, classify and pooling routes are implemented only by the encoder server:
a decoder answers them with `501 Not Implemented` (rerank in the Cohere-style `{"message": …}`
shape, the others as an OpenAI error object).

## Cross-cutting behaviour

**Authentication.** When the server was started with `--api-key` (or `FLLM_API_KEY` is set),
every route except `/`, `/health`, `/metrics`, `/api/tags`, `/api/version`, `/get_model_info`
and `/get_server_info` requires `Authorization: Bearer <key>`; otherwise
`401 {"error":{…}}`.

**Errors.** Generation and embedding errors use the OpenAI shape; rerank errors
use the Cohere-style `{"message":"..."}` body. Other encoder task errors use the
existing OpenAI error object:

```json
{"error":{"message":"prompt is required","type":"invalid_request_error","code":"invalid_request_error"}}
```

`type` is `invalid_request_error` for 4xx and `server_error` for 5xx. Frequently seen cases:
`400` for malformed input, `401` for a bad key, `404` when `model` does not match the loaded
embedding model, `429 inference request limit reached` when the admission limit (128
concurrent requests) is exhausted, `503` when the model worker is unavailable.

**Limits.** Request bodies are capped at 16 MiB (2 MiB on the encoder server).
`prompt + max_tokens` must not exceed the configured context (`--ctx`), the prompt must encode
to at least one token and every token id must be inside the vocabulary. `n` is `1..16`; multiple choices currently require explicit CPU compute and
unconstrained text generation on a stateless model without draft/MTP.

**Request ids.** OpenAI and SGLang responses use `req_<16 hex digits>`, Ollama uses
`ollama_<16 hex digits>`; chat tool calls embed the same id in their call ids.

## Shared sampling parameters

Read by `/v1/chat/completions`, `/v1/completions` (and, from `options` / `sampling_params`,
by the Ollama and SGLang routes). Values present in the request override the server defaults
set with `--temp`, `--top-p`, `--top-k` and the `--min-p`-style flags; invalid values are
rejected instead of ignored.

| Field | Type / range | Default |
| --- | --- | --- |
| `temperature` | number 0 … 100 | `0.0` (greedy) unless `--temp` was given |
| `top_p` | number 0 … 1 | `1.0` unless `--top-p` was given |
| `top_k` | integer 0 … 2147483647 | `0` (disabled) unless `--top-k` was given |
| `min_p` | number 0 … 1 | `0.0` |
| `typical_p` | number 0 … 1 | `1.0` |
| `repetition_penalty` (alias `repeat_penalty`) | number 0.0001 … 100 | `1.0` |
| `presence_penalty` | number −2 … 2 | `0.0` |
| `frequency_penalty` | number −2 … 2 | `0.0` |
| `repeat_last_n` | integer −1 … 2147483647 | `-1` |
| `dry_multiplier` | number 0 … 100 | `0.0` |
| `dry_base` | number 1 … 10 | `1.75` |
| `dry_allowed_length` | integer 0 … 1024 | `2` |
| `dry_penalty_last_n` | integer −1 … 2147483647 | `-1` |
| `dry_sequence_breakers` | array of strings | `["\n", ":", "\"", "*"]` |
| `mirostat` | integer 0, 1 or 2 | `0` |
| `mirostat_tau` | number 0.0001 … 100 | `5.0` |
| `mirostat_eta` | number 0 … 1 | `0.1` |
| `seed` | non-negative integer, or `-1` for “no seed” | unset |
| `logit_bias` | object `{token_id: number}` (values −100 … 100) | empty |

`stop` accepts a string or an array of strings (empty strings are dropped). Matching a stop
string ends generation with `finish_reason: "stop"` and the matched text is not emitted.

**Structured output** (chat, completions and the SGLang/Ollama routes):

- `response_format`: `{"type":"text"}` (no constraint), `{"type":"json_object"}` or
  `{"type":"json_schema","json_schema":{"name":"…","schema":{…}}}`.
- `grammar` plus `grammar_type`: `gbnf` (default), `lark` or `regex`.
- Ollama's `format`: `"json"`, `""` (none) or a JSON schema object.

Constraints are sampler masks, not post-processing; unsupported constructs are rejected
before generation starts.

### Jump-forward decoding

Where a grammar allows exactly one continuation for the next several characters (the fixed keys,
quotes and punctuation of a JSON schema, a literal in a Lark or GBNF rule), the model has nothing to
decide. fLLM asks the grammar for those forced characters, appends them as tokens and lets the model
process all of them in **one** forward pass (the same kind of pass as a prompt chunk) instead of one
pass per token. Sampling continues afterwards as usual. This is the "compressed finite state
machine" idea of SGLang. It applies to `response_format`, `grammar` and `tool_call_grammar`
requests and needs nothing in the request.

What it changes and what it does not:

- The reply is the same as before: forced tokens are streamed as tokens like sampled ones, and
  `usage.completion_tokens` counts them. `finish_reason`, `max_tokens` and stop tokens behave as
  without it.
- With a vocabulary of single-character or byte tokens (for example the test model of
  `fllm-rs make-tiny-model`) a forced character is also the only token the grammar mask would allow, so
  the output is identical to decoding without jump-forward, token for token and seed for seed. The
  tests check this (see below).
- With ordinary subword vocabularies the same text is produced, but the token sequence can differ
  from token-by-token decoding: the forced text is tokenised with the model's tokenizer together with
  the token before it, and the last token of each forced run is not jumped over (it could merge with
  what the model writes next); its characters stay forced, so the next sampled token has to start with
  them. Text that the model chooses afterwards can therefore differ from a run without
  jump-forward, as any change in the token history can.
- Nothing is forced where the grammar may also end or may choose between continuations. JSON schemas
  allow whitespace between tokens by default, which leaves little to force; adding
  `"x-guidance": {"whitespace_flexible": false}` to the schema selects compact JSON and leaves long
  forced runs (the keys of an object, enum values after their first character).
- It is skipped for a sequence (which then decodes token by token) when the request asks for
  `logprobs`, `logit_bias`, `allowed_token_ids`, bad words, `min_tokens` that is not reached yet,
  Mirostat or several choices, for images in the prompt, and while a draft model, MTP or a
  speculative head is active. N-gram speculation works together with it (tested); suffix speculation takes the same path.

Turn it off with `--no-jump-forward` or `FLLM_JUMP_FORWARD=off` (`--jump-forward` forces it on).
`/metrics` reports `fllm_jump_forward_tokens_total` (tokens appended without sampling) and
`fllm_jump_forward_steps_total` (jumps; each costs one forward pass). The same numbers appear as
`forced_tokens`/`jumps` in the runtime's batch statistics.

What has been measured: forward-pass counts on the CPU test model, 12 seeds per grammar, with and
without jump-forward and identical output (`server::tests::jump_forward_matches_plain_decoding_and_needs_fewer_forward_passes`;
the counts include the one prompt pass of every request):

| grammar | forward passes without | with | completion tokens forced |
|---|---|---|---|
| object with fixed keys, enum, boolean (compact) | 486 | 96 | 390 of 486 |
| nested arrays of objects (compact) | 293 | 63 | 230 of 293 |
| Lark literal with alternatives | 440 | 91 | 349 of 440 |
| GBNF literal with alternatives | 182 | 36 | 146 of 182 |
| same object, default flexible whitespace | 827 | 742 | 85 of 827 |
| nested arrays, flexible whitespace | 409 | 409 | 0 of 409 |
| `json_object` | 1150 | 1146 | 4 of 1150 |

What has **not** been measured: wall-clock speed-up on a real model. A forward pass over several
tokens costs more than one over a single token, but on memory-bound decoding (most GPUs and CPUs
at batch size 1) it costs much less than the same number of single-token passes; how much depends on
the model, the hardware and how much of a real schema is fixed text. The numbers above are step counts,
not seconds, and the test model has one character per token, which is the best case for the
amount of forced text (real vocabularies need fewer tokens for the same text, and keep the last
token of each run for the model). A schema with free text everywhere gains nothing.

---

## GET /

No parameters (unauthenticated). Returns the built-in chat page as HTML with
`Cache-Control: no-store` and a restrictive Content-Security-Policy. The page is static —
API credentials are never embedded in the source; it asks for a key when the server runs with
`--api-key`.

```sh
curl -s http://127.0.0.1:8000/ | head -n 3
```

## GET /health

No parameters. Decoder response: `{"status":"ok"}`. Encoder response:
`{"status":"ok","engine":"fllm-rust","architecture":"bert"}`.

```sh
curl -s http://127.0.0.1:8000/health
```

## GET /metrics

No parameters; unauthenticated. Returns `text/plain; version=0.0.4` Prometheus exposition
with two groups of series.

Device placement (`placement.rs`): gauges `fllm_device_fallback_operations` (layer halves that run on the CPU although a GPU was chosen) and
`fllm_device_fallback_whole_model`, counter `fllm_device_fallback_calls_total{operation="..."}`. The same data, with the reasons, is
`device_fallbacks` in `GET /api/studio/status` (`mode`: `device`, `partial`, `mostly_cpu`, `cpu`, `none`). `POST /api/studio/gpu-check`
(`{"device":"cuda:0"}` or `"all"`) runs the GPU check of `fllm-rs doctor --gpu` and answers `results` with one verdict per device.

Model/scheduler counters and gauges: `fllm_requests_total`, `fllm_completion_tokens_total`,
`fllm_model_forward_calls_total`, `fllm_model_batch_rows_total`,
`fllm_model_multirow_calls_total`, gauge `fllm_model_batch_max_rows`,
`fllm_prefill_rows_total`, `fllm_decode_rows_total`, `fllm_draft_proposed_tokens_total`,
`fllm_draft_accepted_tokens_total`, `fllm_scheduler_seconds_total`,
`fllm_batch_build_seconds_total`, `fllm_model_forward_seconds_total`,
`fllm_postprocess_seconds_total`, and `fllm_async_steps_total{result="launched|used|discarded"}` (decode steps launched before the host had the previous one, how many the runtime then asked for, and how many were thrown away; see docs/gpu-backends.md).

API observability (also the whole output of the encoder server's `/metrics`):
`fllm_api_requests_total`, gauges `fllm_requests_running`, `fllm_requests_waiting`,
`fllm_kv_cache_blocks_used`, `fllm_kv_cache_blocks_total`, counters
`fllm_processed_tokens_total`, `fllm_generated_tokens_total`,
`fllm_prefix_cache_hits_total`, `fllm_request_errors_total{status="400"}` (only non-zero
statuses appear), gauge `fllm_tokens_per_second` (last ten seconds) and the histograms
`fllm_time_to_first_token_seconds` and `fllm_request_duration_seconds`.

```sh
curl -s http://127.0.0.1:8000/metrics
```

## GET /v1/telemetry (live telemetry, schema v1)

No parameters. Auth applies like every other route; a key with the telemetry-only scope (see
below) may read this route and nothing else. Returns one JSON snapshot (`telemetry_version`: 1):
hardware readings from the last sampler pass (1 s cadence, 60 samples kept; `age_s` and `stale`
say how old the numbers are) plus the engine counters at answer time:

```json
{
  "telemetry_version": 1,
  "sampled_at": 1766670000.42,
  "age_s": 0.3,
  "stale": false,
  "sampling": true,
  "probe_ms": 1.8,
  "gpus": [{
    "index": 0, "vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090",
    "utilisation_percent": 87, "memory_used_bytes": 12000000000, "memory_total_bytes": 25769803776,
    "memory_free_bytes": 13769803776, "temperature_c": 71, "power_w": 231.5, "power_limit_w": 450,
    "clock_mhz": 2610, "memory_clock_mhz": 10501,
    "pcie_generation": 4, "pcie_generation_max": 4, "pcie_width": 16, "pcie_width_max": 16,
    "pcie_rx_mb_s": 2.0, "pcie_tx_mb_s": 1.0, "driver_version": "555.42.02", "unavailable": []
  }],
  "cpu": {"utilisation_percent": 42.0, "process_percent": 310.0, "process_ticks": 123456,
          "span_s": 1.0, "classes": [{"rank": 0, "cores": 8, "threads": 16, "utilisation_percent": null}],
          "unavailable": []},
  "memory": {"total_bytes": 16000000000, "available_bytes": 9000000000, "used_bytes": 7000000000,
             "process_rss_bytes": 900000000, "container_limited": false, "unavailable": []},
  "disk": {"process_read_bytes_total": 123456789, "process_read_bytes_per_s": 42100000.0, "unavailable": []},
  "engine": {"model": "tiny", "loaded_model": "tiny", "requests_running": 1, "requests_waiting": 0,
             "generated_tokens_per_s": 12.3, "prompt_tokens_per_s": 40.0, "cache_hits": 2,
             "speculation": {"acceptance_rate": 0.75}, "expert_cache": null}
}
```

Fields by group:

- `gpus[]`: `utilisation_percent`, `memory_used_bytes`/`memory_total_bytes`/`memory_free_bytes`,
  `temperature_c`, `power_w`/`power_limit_w`, `clock_mhz`/`memory_clock_mhz`, PCIe link
  (`pcie_generation`, `pcie_generation_max`, `pcie_width`, `pcie_width_max`,
  `pcie_path_generation`, `pcie_path_width`) and rate
  (`pcie_rx_mb_s`, `pcie_tx_mb_s`), `driver_version`. NVIDIA is read through NVML
  (`libnvidia-ml.so.1` / `nvml.dll`, the `nvidia-smi` library) loaded at run time in every
  build (`FLLM_NVML_PATH` overrides the file), opened once and kept; AMD on Linux through the
  amdgpu sysfs files (`FLLM_SYSFS_ROOT` overrides `/sys`). A field that cannot be read is
  `null` with a `<field>_unavailable` reason and an entry in the card's `unavailable` list; a
  sensor that reports 0 is reported as 0. On AMD, `pcie_generation`/`pcie_width` are the
  card's own current link and `pcie_generation_max`/`pcie_width_max` its capability, while
  `pcie_path_generation`/`pcie_path_width` are the bottleneck of the whole path (the
  slowest/narrowest hop between the root port and the card) and are claimed only when every
  hop could be read. AMD clocks come from the hwmon `freq1_input` (graphics) and
  `freq2_input` (memory) files in Hz, with the active `pp_dpm_sclk`/`pp_dpm_mclk` level as
  the fallback. The amdgpu `pcie_bw` file counts sent/received messages plus the maximum
  payload size (kernel documentation, `gpu/amdgpu`); it does not count bytes, and the driver
  waits one second per read, so no MB/s rate is reported for AMD cards.
- `cpu`: whole-processor and this-process utilisation (percent; process percent can exceed 100),
  `classes` (cores/threads and utilisation percent per performance class; the class of each
  logical processor comes from the CPU topology and the use from the per-processor
  `cpu0`, `cpu1`, ... lines of `/proc/stat` over the same window), `span_s` the two readings
  covered. On Windows the readings come from `GetSystemTimes`/`GetProcessTimes`, on macOS
  from `host_processor_info`/`proc_pid_rusage`.
- `memory`: host totals, or the container's cgroup limit when it is smaller
  (`container_limited: true`; the limit is the total, the headroom the available), plus this
  process's resident set. The cgroup reader is shared with the expert cache and reads both
  v2 (`memory.max`) and v1 (`memory.limit_in_bytes`); on Windows the totals come from
  `GlobalMemoryStatusEx` and the resident set from `GetProcessMemoryInfo`, on macOS from
  `host_statistics64`/`task_info`.
- `disk`: bytes this process read from storage since start (Linux `/proc/self/io`, Windows
  `GetProcessIoCounters`, macOS `proc_pid_rusage`) and the rate over the last sample interval.
- `engine`: the loaded model (`model`, `loaded_model`, `model_arch`), requests running/waiting
  and totals, prompt and generated token rates (both over the last ten seconds, the same
  window the Prometheus `fllm_tokens_per_second` gauge uses; an idle server reports 0),
  output-cache hits/misses, prefix-cache hits, speculation (`steps`, `proposed`, `accepted`,
  `emitted`, `acceptance_rate`, `mean_accepted_length`, `mean_tokens_per_step`,
  `speedup_estimate`), the expert-cache status (`null` when no expert layer streams from the
  host), text-free per-sequence rows (`running_slots`: `slot`, `state`, `prompt_tokens`,
  `generated_tokens`, `age_s`, `tokens_per_s`), the placement (`placement`: layers on the
  card and on the CPU, whole-model-on-CPU, the weight format, and the KV cache blocks in use
  and in total) and the OTLP tracer stats. No prompt, answer or client address is ever
  included.

Sampling costs nothing when nobody polls: the sampler thread starts at the first telemetry
request and stops after 10 s without one, so decoding speed is unchanged with no monitor attached.
One sample pass runs at a time. Reads never happen on the inference step thread. A request
whose newest sample is older than three seconds (for example the first poll after a pause)
takes a new sample instead of answering with the old one; the handler waits at most two
seconds for it and otherwise answers with empty sensors and the reason, so a slow or hanging
driver call delays the sample (visible as `age_s`/`stale`), never a request without that
limit.

Polling once per second costs the sampler one pass per second (a few milliseconds of file
reads and driver calls on its own thread; the passes land in `probe_ms`). Measured on a
release build against a small model (see the table in `docs/user/commands.md`, "monitor"):
12 alternating rounds with and without polling leave the decode rate unchanged within the
round-to-round spread, and one telemetry request answers in a few milliseconds (it reuses
the running sampler's newest sample).

A telemetry-only key reads this route and no other (`--telemetry-key KEY`, comma-separated
`FLLM_TELEMETRY_KEY`, or a Studio key created with `"telemetry": true`); it gets
403 `telemetry_key_forbidden` everywhere else, chat completions included. Full keys read it too.
A telemetry-only key on its own does not turn authentication on: with no full key configured
the server stays as open as it was without one, and the telemetry key only restricts the
client that presents it (to this route). The start-up warning about an open port and the web
page follow the same rule, because both read `auth_required`, which counts only full keys.

## GET /admin/diagnostics

Admin only (like the other `/admin/*` routes; a client on this machine reaches it through
the local-browser rule). Answers the finished diagnostics bundle as plain text: versions,
devices, allow-listed configuration (secret values are never read in, only set/unset), doctor
lines and the last log lines, with keys, tokens, Authorization headers, URL passwords,
prompts and home paths removed. The desktop app shows and saves exactly this text; when the
server does not run, the app runs `fllm-rs doctor --bundle --print` instead.

```sh
curl -s http://127.0.0.1:8000/v1/telemetry
curl -s -H "Authorization: Bearer $FLLM_TELEMETRY_KEY" http://127.0.0.1:8000/v1/telemetry
fllm-rs monitor --url http://127.0.0.1:8000 --once
```

## GET /v1/models

No parameters (auth applies). Returns the single loaded model:

```json
{"object":"list","data":[{"id":"model-q4_k_m","object":"model","created":1730000000,"owned_by":"fllm"}]}
```

The id is the `--model-name` value or, by default, the model file stem. On the encoder server
the entry carries `architecture: "bert"` and `embedding_dimensions` instead of `created`.

```sh
curl -s http://127.0.0.1:8000/v1/models
```

## POST /v1/chat/completions

Request fields:

| Field | Notes |
| --- | --- |
| `messages` | Required, non-empty array. Roles: `system`, `developer`, `user`, `assistant`, `tool`, `function`. Content is a string, or an array of `{"type":"text","text":…}` parts (vision models also accept `image_url` parts with PNG/JPEG data URLs, at most four images). Assistant messages may carry `tool_calls`. |
| `model` | Optional; echoed back, not validated against the loaded model |
| `max_tokens`, `max_completion_tokens` | Integer; default `128` |
| `stream` | Boolean; default `false` |
| `temperature`, `top_p`, `top_k`, … | See the shared sampling table |
| `stop` | String or array of strings |
| `n` | Integer `1..16`; see shared-prompt limits in [api-compat.md](api-compat.md) |
| `logprobs`, `top_logprobs` | Boolean and integer `0..20` (top_logprobs requires logprobs:true) |
| `stream_options.include_usage`, `stream_options.continuous_usage_stats` | Booleans (default `false`); final usage-only chunk (`include_usage`) and running `usage` on every SSE delta chunk (`continuous_usage_stats`) |
| `priority` | Integer `i32` (default `0`; smaller served first under `--scheduling-policy priority`); can also be supplied via the `X-Vllm-Priority` HTTP header (also honored on `/v1/completions`, `/v1/responses`, `/v1/messages`) |
| `truncate_prompt_tokens`, `truncation_side` | Integer `-1` (keep full prompt) or `>= 1` to trim encoded prompt tokens on `/v1/chat/completions` and `/v1/completions`; `truncation_side` is `"left"` (default, keeps the tail) or `"right"` (keeps the head) |
| `min_tokens`, `ignore_eos`, `stop_token_ids` | Minimum generation length, EOS suppression, explicit vocabulary stop IDs |
| `reasoning_effort` | Passed through to chat_template_kwargs.reasoning_effort. On a model with a thinking switch (`capabilities.thinking.control` is `toggle`) it also switches thinking on, `none` switches it off, and `low` / `medium` set a thinking budget of 512 / 2048 tokens (`high` is unlimited); see [Thinking](#thinking) |
| `thinking_budget` | Integer, at least 1: the most tokens the reasoning block may use before the server ends it itself, see [Thinking](#thinking). Not with `n > 1` |
| `tools` | Array of `{"type":"function","function":{"name":…,"parameters":{…}}}`; only `function` tools |
| `tool_choice` | `"none"`, `"auto"`, `"required"` or `{"type":"function","function":{"name":"…"}}`; default `auto` when tools are present, otherwise `none` |
| `parallel_tool_calls` | Boolean; default `true`. `false` rejects a reply containing more than one call |
| `tool_call_grammar` | Boolean; default `false`. With `tools`, constrains decoding, see [Constrained tool calls](#constrained-tool-calls) |
| `response_format` | See structured output |
| `grammar`, `grammar_type` | See structured output |
| `chat_template_kwargs` | Object merged into the Jinja chat-template context |

Rendering: messages go through the GGUF chat template; without a template a plain
`role: content` transcript is used. When `tool_choice` forces a call (or `response_format` is
not `text`), `enable_thinking` is set to `false` in the template context. A required tool call
and `response_format` cannot be combined (`400`).

Response (non-streaming):

```json
{
  "id": "req_0000000000000001",
  "object": "chat.completion",
  "created": 1730000000,
  "model": "model-q4_k_m",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "…",
      "reasoning_content": "…",
      "tool_calls": [{"id":"call_req_…_0","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Berlin\"}"}}]
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 21, "completion_tokens": 34, "total_tokens": 55},
  "timings": {"prompt_n": 21, "prompt_ms": 4.2, "prompt_per_second": 5000.0,
              "predicted_n": 34, "predicted_ms": 680.0, "predicted_per_second": 50.0}
}
```

- `reasoning_content` appears only when the model's output contained a reasoning block
  (`…` or a template-specific `<…think…>` span).
- `tool_calls` appears only when calls were produced; then `content` is `null` and
  `finish_reason` is `tool_calls`.
- `finish_reason` is `stop`, `length` or `tool_calls`.
- `usage` and `timings` are present on every non-streaming completion; the shortcut response
  for `max_tokens: 0` carries `usage` but no `timings` and answers with
  `finish_reason: "length"` and zero `completion_tokens`.

Simple request:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"max_tokens":32}'
```

With tools (the model answers with `tool_calls` instead of text when it decides to call one):

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role":"user","content":"Weather in Berlin?"}],
    "max_tokens": 128,
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
      }
    }],
    "tool_choice": "auto"
  }'
```

Streaming (`stream: true`) emits server-sent events: one `data:` line per chunk,
a finish chunk per choice with `timings`, then `data: [DONE]`. With
`stream_options.include_usage: true`, a separate final chunk has `choices: []`
and aggregate `usage`; `stream_options.continuous_usage_stats: true` also attaches
running `usage` to every delta chunk. Chunk objects are
`chat.completion.chunk` with `choices[0].delta` holding `content`, `reasoning_content` or
`tool_calls`; the closing chunk has `"delta":{}` plus `finish_reason`. Generation errors
arrive as an `event: error` whose `data` is `{"error": "…"}`.

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":64,"stream":true}'
```

JSON-Schema constrained reply:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Give me a person."}],
       "max_tokens":64,
       "response_format":{"type":"json_schema","json_schema":{"name":"person","schema":{
         "type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},
         "required":["name","age"],"additionalProperties":false}}}}'
```

## Tools and reasoning

Models write tool calls and reasoning in family-specific formats. The server reads them with a
*tool parser* (`rust/engine/src/tool_parsers.rs`) and a *reasoning parser*
(`rust/engine/src/reasoning.rs`), both chosen when the model is loaded and shared by
`/v1/chat/completions`, `/v1/messages`, `/v1/responses` and the Ollama chat routes. The
startup log names the choice (`tool parser: …, reasoning parser: …`).

Selection, first match wins: `--tool-parser` / `--reasoning-parser` (see
[configuration](configuration.md)), then markers in the model's chat template, then
`general.architecture`, then the Hermes/Qwen format and `<think>` tags. `auto` (the default)
means "choose from the model"; `none` turns a parser off.

### What every parser guarantees

- A tool call leaves the server as `{"id","type":"function","function":{"name","arguments"}}`
  with `arguments` a JSON *string*; `/v1/messages` and `/v1/responses` read exactly these
  fields. Call ids are `call_<request>_<n>`.
- Streaming never shows half a marker: text is buffered at marker boundaries, and a call
  appears once its span is complete. Content, reasoning and the list of calls only grow.
- A span that does not decode (broken JSON, unterminated tag, generation cut off by
  `max_tokens`) is returned unchanged as `content`; it never fails the request and never
  panics. The same holds for a call to a function the request did not declare.
- A call to a declared function whose arguments violate its JSON schema is an error
  (`422` / SSE `error` event), as before.
- Formats that carry arguments as text (XML styles) are typed with the tool's parameter
  schema: `3` becomes a number for an `integer` parameter and stays `"50667"` for a `string`
  parameter. Without a schema type, JSON literals (numbers, booleans, `null`, arrays, objects)
  are interpreted and everything else stays text.
- Many families put their markers into control tokens that plain detokenization drops
  (MiniCPM5's `<function`, `<param`, Mistral's `[TOOL_CALLS]`, Harmony's `<|channel|>` …). While a
  request declares tools, the server keeps exactly these tokens visible.

### Constrained tool calls

Small models often write a command as plain text or break the JSON of a call. Send
`"tool_call_grammar": true` together with `tools` and the reply is limited to either

- ordinary text that cannot contain the opening marker of a call (prose never turns into a
  call by accident), or
- one call, or several unless `parallel_tool_calls` is `false`, in the exact format of the
  model's tool parser, with a declared function name and arguments that follow that
  function's JSON schema (required keys, types, enums). For the `<tool_call>` formats
  (`hermes`, `qwen3_coder`) a sentence may come before the first call ("Let me read the
  file." followed by the call), because models such as Qwen3-4B-Instruct-2507 write one.

`tool_choice: "required"` removes the text branch, `{"type":"function","function":{"name":…}}`
also limits the names to that function. Without `tool_call_grammar`, a required call is
generated as bare, compact JSON (no free whitespace). A forced call without `max_tokens` is
limited to 8192 tokens, not to the rest of the context; when the limit ends it before the
call is complete, the reply is the error "generation ended before a complete function call
was produced; increase max_tokens". If the chat template opens the reasoning block itself
(Qwen3-Thinking-2507, DeepSeek-R1 distills), a forced call or a `response_format` request
gets the block closed empty first, so the JSON is the answer and not reasoning.

Formats with a grammar: `hermes` (also Qwen2.5/3, Granite 4), `qwen3_coder` (XML; integer,
number, boolean and enum parameters are typed, nested values use their JSON schema; other
string constraints such as `pattern` are not enforced), `llama3`, `mistral`
(`[TOOL_CALLS]name[ARGS]{…}`) and `granite3`. For any other parser the server logs one line and
leaves generation unconstrained (the field is accepted). The grammar starts at the first
generated token, so `enable_thinking` is set to `false` like for other constrained requests;
when the prompt still ends inside an open reasoning block the grammar is skipped. It cannot
be combined with `response_format` or `grammar` (`400`), and not with `n > 1` / `best_of`.
Only `/v1/chat/completions` reads the field.

### Tool parsers (`--tool-parser`)

| id (aliases) | Wire format | Source |
| --- | --- | --- |
| `hermes` (`qwen`, `qwen3`, `granite`) | `<tool_call>{"name":…,"arguments":…}</tool_call>` | derived from the Qwen2.5/Qwen3, Hermes-2/3 and Granite-4 templates |
| `qwen3_coder` (`nemotron`, `qwen3.5`) | `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` | derived from the Qwen3-Coder, Qwen3.5, Nemotron-3 and Step-3.5 templates |
| `glm` (`glm-4.6`, `laguna`) | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` | derived from the GLM-4.6/4.7 and Laguna templates |
| `minicpm` (`minicpm5`) | `<function name="NAME"><param name="KEY">VALUE</param></function>`; values with `<`, `&` or a newline sit in `<![CDATA[…]]>` | derived from the MiniCPM5 template and vocabulary (`<function`, `<param`, `</param>`, `</function>` are control tokens) |
| `llama3` (`llama`, `python_tag`) | `{"name":…,"parameters":…}` as the whole reply, or after `<\|python_tag\|>`; several calls separated by `;` | derived from the Llama 3.1/3.3 templates. UNVERIFIED: the built-in tool syntax `brave_search.call(query=…)` is not parsed (it stays content) |
| `mistral` (`ministral`, `devstral`) | `[TOOL_CALLS][{…}]` (v0.3, Nemo) and `[TOOL_CALLS]NAME[CALL_ID]id[ARGS]{…}` (Small 3.x, Devstral, Ministral) | derived from the Nemo, Small-3.2 and Devstral templates |
| `deepseek` (`r1`) | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{json}<｜tool▁call▁end｜>…`; R1 and V3 write `function<｜tool▁sep｜>NAME` + a ```` ```json ```` block | derived from the V3.1 and R1-Distill templates |
| `deepseek_v32`, `deepseek_v4` (`deepseek_v41`) | `<｜DSML｜function_calls>` (V3.2) / `<｜DSML｜tool_calls>` (V4) and spaced `<｜ DSML ｜tool_calls>` (V4.1) with `invoke name` and `parameter name string="true\|false"` | derived from the V3.2/V4/V4.1 templates. UNVERIFIED: whether the DSML tags are single tokens in the vocabulary |
| `kimi` (`k2`) | `<\|tool_calls_section_begin\|><\|tool_call_begin\|>functions.NAME:N<\|tool_call_argument_begin\|>{json}<\|tool_call_end\|>…` | derived from the Kimi-K2 templates |
| `gpt_oss` (`harmony`) | Harmony: `<\|channel\|>commentary to=functions.NAME <\|constrain\|>json<\|message\|>{json}<\|call\|>`; with the default reasoning parser the channels are split first | derived from the gpt-oss template |
| `gemma4` | `<\|tool_call>call:NAME{key:<\|"\|>text<\|"\|>,n:3}<tool_call\|>` | derived from the Gemma 4 template |
| `functiongemma` | `<start_function_call>call:NAME{key:<escape>text<escape>}<end_function_call>` | UNVERIFIED: from Google's FunctionGemma card, no template available |
| `minimax` (`minimax_m2`) | `<minimax:tool_call><invoke name="NAME"><parameter name="K">V</parameter></invoke></minimax:tool_call>` | derived from the MiniMax-M2 template. MiniMax-M3's namespaced, nested-XML format is not supported |
| `minimax_m1` (`apriel`) | `<tool_calls>` with one JSON call per line or a JSON array, `</tool_calls>` | derived from the MiniMax-M1 and Apriel templates |
| `granite3` | `<\|tool_call\|>[{"name":…,"arguments":…}]` | derived from the Granite-3.3 template (Granite 4 uses `hermes`) |
| `phi4` (`functools`) | `functools[{"name":…,"arguments":…}]`; the word alone in prose is ignored | UNVERIFIED: from vLLM's Phi-4-mini parser and the Firefunction-v2 template, no Phi-4-mini template available |
| `lfm2` (`lfm`) | `<\|tool_call_start\|>[name(key="value", n=3), …]<\|tool_call_end\|>` (Python call syntax; JSON inside the brackets is accepted too) | derived from the LFM2.5 template. Positional arguments are not supported |
| `k2horizon` | `<ifm\|tool_calls><ifm\|tool_call>…</ifm\|tool_call></ifm\|tool_calls>` with JSON, `NAME` + `<ifm\|arg_key>`/`<ifm\|arg_value>`, or the typed form with `<ifm\|arg_type>` | derived from the K2-Horizon template (`tool_call_format` json, xml, xml_typed) |
| `none` | no parsing \| |

Not covered: Seed-OSS (`<seed:tool_call>`), Hunyuan (`<tool_sep>` tags), Command-R, Functionary and
other families; pick the closest id with `--tool-parser` if the wire format matches, or `none`.

If a model's calls come back as plain text, the log line shows which parser was chosen; the
usual causes are a template without the model's marker (use `--tool-parser`) and a tokenizer
that does not store the markers as tokens.

### Thinking

`capabilities.thinking` of `GET /api/studio/status` (`model.capabilities`) and of every entry of `GET /v1/models` tells what the loaded
model can do about thinking. The server reads it from the chat template (the variables `enable_thinking`, `thinking`,
`reasoning_effort`, the reasoning markers), the reasoning parser it picked and the architecture:

```json
{"supported": true, "control": "toggle", "variable": "enable_thinking", "levels": ["off","low","medium","high"], "default": "high"}
```

| `control` | Models | What a client can do |
| --- | --- | --- |
| `none` | Llama, Mistral, Gemma 3 and others without a thinking mode (`supported` is `false`) | nothing; the Studio hides its Thinking chip |
| `toggle` | Qwen3, Qwen3.5, GLM, Gemma 4, Granite 3.3 and other templates with a switch | `off`, or `low` / `medium` / `high`, where the levels are budgets enforced by the server |
| `effort` | gpt-oss and other templates that take `reasoning_effort` | `low`, `medium`, `high`, handed to the template; the model scales its own thinking |
| `always` | DeepSeek-R1 distills, QwQ and Qwen3-Thinking-2507: templates whose generation prompt opens a reasoning block | nothing to switch (an explicit `thinking_budget` still applies) |

A template that merely mentions `<think>` and `</think>` (Qwen3 templates do, to show earlier reasoning in the history) is not `always`:
what counts is the part after the last `add_generation_prompt`. Qwen3-4B-Instruct-2507 therefore reports `none`, Qwen3-4B-Thinking-2507
`always` and the hybrid Qwen3-4B `toggle`.

`variable` is the template variable the switch or level goes into, `default` the level the model uses when a request says nothing.
The detection is a reading of the template, not a test of the model: a template that handles thinking in a way the reader does not
know shows as `none` or `always`, and `chat_template_kwargs` still reaches the template.

**Thinking budget.** With `thinking_budget` (or `reasoning_effort` `low` / `medium` on a `toggle` model) the server watches the
reasoning block. When it has used the budget's number of tokens and is still open, the server closes it itself: it appends the
model's closing tag and a line break to the context (`</think>` for the Qwen/DeepSeek family, the matching tag of the other
formats), ends the first generation and continues from prompt + reasoning + closing tag, so the model writes its answer next.
The client sees one uninterrupted stream (`reasoning_content` deltas, then `content`). Details:

* The forced tokens count as completion tokens (they are part of the context), the reasoning part of `reasoning_tokens` is
  at most the budget plus the closing tag. `prompt_tokens` stays the size of the original prompt.
* The continuation is a second request internally. It reuses the prefix cache for the prompt; the reasoning tokens are
  prefilled again unless the cache still holds them (`timings` then describe the continuation).
* A block the model closed before the budget is left alone, as is a reply without a reasoning block.
* Not applied (the request runs as without a budget) for constrained output (`response_format`, grammars, forced tool
  calls), images, and for reasoning formats that have no closing tag to write (`gpt_oss`, which uses `reasoning_effort`).
  `n > 1` with an explicit `thinking_budget` is refused (`400`).
* If `max_tokens` leaves no room for an answer after the closing tag, the budget is not applied.

### Reasoning parsers (`--reasoning-parser`)

The text is split into `reasoning_content` (in streams: `delta.reasoning_content`) and
`content`; the prompt decides whether the thinking block is already open (templates such as
K2-Horizon, QwQ or DeepSeek-R1 end the prompt with an open tag).

| id (aliases) | Reasoning block |
| --- | --- |
| `think` (`qwen3`, `deepseek_r1`, `glm`, `minimax`) | `<think>` … `</think>` (default); also any open `<…think…>` tag at the end of the prompt |
| `ifm` (`k2horizon`) | `<ifm\|think>`, `<ifm\|think_fast>`, `<ifm\|think_faster>`; the block ends at *any* of `</ifm\|think>`, `</ifm\|think_fast>`, `</ifm\|think_faster>` |
| `mistral` | `[THINK]` … `[/THINK]` |
| `seed` | `<seed:think>` … `</seed:think>` |
| `minimax_m3` | `<mm:think>` … `</mm:think>` |
| `gemma4` | `<\|channel>thought` … `<channel\|>`. UNVERIFIED: token spelling taken from the Gemma 4 template only |
| `gpt_oss` (`harmony`) | channel `analysis` is reasoning; `final` and a recipient-less `commentary` preamble are the answer; messages to `functions.NAME` go to the tool parser; messages to other recipients are not shown |
| `none` | no reasoning split |

## POST /v1/completions

Request fields: `prompt` (required — a string, or a non-empty array of integer token ids),
`model`, `max_tokens` / `max_completion_tokens` (default `128`), `stream` (default `false`),
`stop`, `temperature`, `top_p`, `top_k`, the shared sampling fields, `n` (`1..16` under the shared-prompt limits),
`priority` (or `X-Vllm-Priority` header), `truncate_prompt_tokens` / `truncation_side`, and the
structured-output fields (`response_format`, `grammar`, `grammar_type`). `tools` is ignored on
this route.

Response uses `object: "text_completion"` and `choices[0].text`:

```json
{"id":"req_…","object":"text_completion","created":…,"model":"model-q4_k_m",
 "choices":[{"index":0,"text":" Paris","finish_reason":"stop"}],
 "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7},
 "timings":{"prompt_n":5,"prompt_ms":1.1,"prompt_per_second":4545.4,
            "predicted_n":2,"predicted_ms":30.0,"predicted_per_second":33.3}}
```

Streaming chunks are `text_completion` objects with indexed choices carrying `text`.
Finish chunks contain `timings`; `stream_options.include_usage: true` adds a separate
usage-only chunk with empty choices, and `stream_options.continuous_usage_stats: true`
attaches running `usage` to every SSE delta chunk. The stream ends with `data: [DONE]`.
Completions also accepts integer `logprobs: 0..5` and `echo: true`. Echoed prompt text
has no probabilities because the prefill LM head retains only the last position.
All non-streaming usage includes cached prompt and reasoning token details; see
[api-compat.md](api-compat.md) for probability and visibility conventions.

```sh
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0}'
```

```sh
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"1, 2, 3,","max_tokens":24,"stream":true}'
```

## POST /v1/embeddings (aliases: /api/embed, /api/embeddings)

Request fields:

| Field | Notes |
| --- | --- |
| `input` or `prompt` | String, integer token array, or an array of either; batch size 1 … 32. Each input must fit the model context |
| `model` | Optional; must equal the served model name when present (decoder: `404`, encoder: `400` otherwise) |
| `encoding_format` | `float` (default) or `base64` (little-endian F32 bytes, standard base64) |
| `dimensions` | Decoder: must equal the model hidden size. Encoder: optional truncation to `1 … hidden`, followed by re-normalization |
| `pooling` | Decoder: `mean` (default) or `last`. Encoder: `cls`/`mean`/`last`, default taken from the GGUF `bert.pooling_type` metadata |

Response:

```json
{"object":"list","model":"bge-small","data":[{"object":"embedding","index":0,"embedding":[0.01,-0.02]}],
 "usage":{"prompt_tokens":6,"total_tokens":6},
 "embeddings":[[0.01,-0.02]],"embedding":[0.01,-0.02],
 "prompt_eval_count":6,"total_duration":1234567}
```

`embeddings`, `embedding`, `prompt_eval_count` and `total_duration` (nanoseconds) are extra
fields beyond the OpenAI shape; the Ollama-style clients read them.

```sh
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":["a sentence","another sentence"],"pooling":"mean"}'
```

```sh
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer secret' \
  -d '{"input":"single text","encoding_format":"base64"}'
```

## POST /v1/images/embeddings

Requires a loaded `--mmproj`. Request: `{"image_url":"data:image/png;base64,…"}` (PNG/JPEG
data URL). Response: `{"model":…,"engine":"fllm-rust","tokens":<image token count>,
"dimensions":<hidden size>,"data":[[ … ]]}` where `data[0]` is the projected image embedding.

```sh
curl -s http://127.0.0.1:8000/v1/images/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"image_url":"data:image/png;base64,iVBORw0KGgo…"}'
```

## POST /v1/images/generations

Draws pictures with a diffusion model (Z-Image-Turbo, FLUX.1 schnell and dev, FLUX.2 klein, Stable Diffusion XL). The model is loaded by the first request and stays loaded.

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | Text of the picture |
| `model` | required | Diffusers directory, Hugging Face repo id, or a `.safetensors` / `.gguf` file (path, `owner/repo:path/to/file`, `hf://owner/repo/path/to/file`) |
| `size` | `1024x1024` | Width x height |
| `steps` | 8 | Denoising steps, 1 to 64 |
| `cfg_scale` | 0 | Guidance: a second pass per step with `negative_prompt` (Z-Image), the guidance embedding (FLUX.1 dev). Stable Diffusion XL: 0 takes 5.0, or no guidance for a model with `trailing` time steps (Turbo, Lightning); 1 turns it off |
| `negative_prompt` | empty | Used with `cfg_scale` above 0 (Stable Diffusion XL: above 1) |
| `seed` | random | The answer contains the seed that was used |
| `n` | 1 | Number of pictures, 1 to 4, with the seeds `seed`, `seed + 1`, ... |
| `quant` | automatic | `f32`, `bf16`, `q8_0` or `q4_k` for the weights; automatic takes the best one that fits into the free memory |
| `max_sequence_length` | 512 | Longest prompt in tokens |
| `text_encoder`, `text_encoder_2`, `vae` | known defaults | Separate files for a single-file model |
| `loras` | none | Paths, or objects with `path` and `strength` |
| `step_cache` | off | Threshold of the step cache, above 0 up to 1, see below |
| `response_format` | `b64_json` | `url` leaves the picture data out of the answer |

Besides the picture an entry of `data` reports `device`, `weight_quant`, `files_used`, `cpu_fallbacks`, the time of each stage in `stage_ms`
and `steps_reused`.

### Stable Diffusion XL

`model` is a diffusers folder or repository, or one `.safetensors` file in the original layout. A whole checkpoint has text encoders and VAE inside; for a
file with only the UNet they come from `stabilityai/stable-diffusion-xl-base-1.0`. Width and height are multiples of 32, 20 to 30 steps are usual (the
default of 8 is meant for distilled models). The sampler is Euler, or DDIM if the folder asks for it, on the noise schedule of the model; a checkpoint
that carries the marks `v_pred` and `ztsnr` is computed accordingly. A LoRA acts on the linear layers and the convolutions of the UNet; its parts for
the text encoders are reported as skipped. The refiner, image to image and ControlNet are not built.

### Step cache

With `step_cache` the first transformer block of every step runs and is compared with the last fully computed step (relative L1 distance of its
residual). At or below the threshold the other blocks are skipped and their last result is added again. This is the First Block Cache of
diffusers with the same meaning of the threshold; the tests compare pictures and skipped steps with diffusers. The picture changes, so it is off
unless a request asks for it. It helps with many steps (FLUX.1 dev with 20 to 50); the few steps of a distilled model such as Z-Image-Turbo or
FLUX.1 schnell differ too much from each other. `steps_reused` counts the skipped passes, with guidance there are two passes per step. Stable Diffusion XL has no step cache. The cache
needs memory for three tensors of the hidden states per pass (up to 230 MB per pass at 1024x1024); without that memory the picture is drawn
without it and `steps_reused` is 0.

## POST /v1/videos/generations

Draws videos with a Wan model: Wan2.1 T2V (1.3B, 14B), Wan2.2 TI2V 5B (text or a start picture) and Wan2.2 T2V A14B. The model is loaded by the first
request and stays loaded; one video at a time.

| Field | Default | Meaning |
|---|---|---|
| `prompt` | required | Text of the video |
| `model` | required | Diffusers directory, Hugging Face repo id, or a transformer in one `.safetensors` / `.gguf` file (path, `owner/repo:path/to/file`). For a single file tokenizer, VAE, scheduler and the UMT5-XXL encoder (11 GB) come from the repositories of `Wan-AI` |
| `model_low_noise` | none | The second file of a Wan2.2 A14B, for the late steps; `model` is then the high-noise file |
| `size` | `832x480` | Width x height, multiples of 16 |
| `num_frames` | 17 | 4 k + 1: 5, 17, 33, 81, ... |
| `fps` | 16 | Frames per second of the file, 1 to 120 |
| `steps` | 20 | Denoising steps, 1 to 100 |
| `guidance` | 5.0 | Classifier-free guidance; 1.0 saves the second pass per step |
| `negative_prompt` | empty | Used by the second pass |
| `image` | none | Start picture as base64 or data URL (Wan2.2 TI2V only) |
| `seed` | random | The answer contains the seed that was used |
| `quant` | automatic | `f32`, `bf16`, `q8_0` or `q4_k`; automatic takes the best one whose transformer fits beside the values of the video |
| `loras` | none | Paths, or objects with `path` and `strength` |
| `step_cache` | off | Threshold of the step cache, see [above](#step-cache) |
| `response_format` | `avi` | `avi` (MJPEG), `apng` (lossless, plays in a browser), `b64_json` (the AVI in the answer as well) |

An entry of `data` has the `url` of the file and reports `device`, `weight_quant`, `cpu_fallbacks`, `stage_ms`, `vae_tiling` and `steps_reused`.
`GET /api/studio/media/video/status` tells stage and step of the running video, `POST /api/studio/media/video/cancel` ends it after its step; closing the
connection ends it as well. Measured times and memory are in [colab-t4-2026-12.md](colab-t4-2026-12.md#6-video-generation).

## POST /tokenize

Request: `content` (string, required), `add_special` (boolean).

- Decoder server: `add_special` defaults to `false` (no BOS); response
  `{"tokens":[…],"count":N}`.
- Encoder server: `add_special` defaults to `true`; response `{"tokens":[…]}` (no `count`).

```sh
curl -s http://127.0.0.1:8000/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"content":"Grüße!","add_special":false}'
```

## POST /detokenize

Request: `tokens` (array of integer ids; the decoder route also accepts a non-empty string,
which is tokenized first). Response: `{"content":"…"}`.

```sh
curl -s http://127.0.0.1:8000/detokenize \
  -H 'Content-Type: application/json' \
  -d '{"tokens":[15043,29892]}'
```

---

## Ollama compatibility

### GET /api/tags

No parameters (unauthenticated). Returns one entry for the loaded model:
`{"models":[{"name":…,"model":…,"modified_at":<ISO-8601>,"size":0,"digest":"",
"details":{"family":<model arch>,"parameter_size":"","quantization":""}}]}`.

### GET /api/version

No parameters (unauthenticated). Response: `{"version":"0.4.1-rust"}`.

### POST /api/generate

Request fields: `prompt` (required string, or array of integer token ids), `model` (optional),
`stream` (default **`true`**), `options` (object; non-object is rejected) and the
structured-output fields.

`options` keys: `temperature` (default `0.0`), `top_p` (default `1.0`), `top_k` (default `0`),
`repeat_penalty`/`repetition_penalty` (default `1.0`), `stop`, `num_predict`, plus the shared
sampling fields. `num_predict` defaults to `min(128, context − prompt_tokens)`; a negative
value selects `min(512, context − prompt_tokens)`.

Streaming uses `application/x-ndjson`: intermediate lines carry `"done":false` and either
`response` (text delta) or an `error`, the final line has `"done":true` plus
`total_duration` (nanoseconds), `load_duration` (0), `prompt_eval_count`, `eval_count` and
`done_reason`.

```sh
curl -s http://127.0.0.1:8000/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Why is the sky blue?","stream":false,"options":{"temperature":0.7,"num_predict":64}}'
```

### POST /api/chat

Request fields: `messages` (required, non-empty), `model`, `stream` (default `true`),
`options` (as above), `tools`, `tool_choice`, `parallel_tool_calls` (as in the OpenAI route)
and `format` (`"json"`, `""` or a schema object; `format` also disables template thinking).

Non-streaming response: `{"model":…,"created_at":…,"message":{"role":"assistant","content":…,
"tool_calls":[…]},"done":true,"total_duration":…,"load_duration":0,"prompt_eval_count":…,
"eval_count":…,"done_reason":…}`. Tool calls use the Ollama shape:
`[{"function":{"name":"get_weather","arguments":{"city":"Berlin"}}}]`.

```sh
curl -s http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"stream":false,"messages":[{"role":"user","content":"Hello"}]}'
```

---

## SGLang compatibility

### POST /generate

Request fields: `prompt` (required; `text` is accepted as an alias), `sampling_params`
(object) and/or top-level `max_new_tokens`/`max_tokens`, `stop`, `temperature`, `top_p`,
`top_k`, `repetition_penalty`, plus the structured-output fields.

`max_tokens` resolution: `sampling_params.max_new_tokens` → top-level `max_new_tokens` →
top-level `max_tokens` → `128`. Inside `sampling_params`: `temperature` (default `0.0`),
`top_p` (default `1.0`), `top_k` (default `0`), `repetition_penalty` (default `1.0`), `stop`.
Responses are always non-streaming:

```json
{"text":"…","meta_info":{"id":"req_…","finish_reason":{"type":"stop"},
                          "prompt_tokens":5,"completion_tokens":12}}
```

```sh
curl -s http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"def add(a, b):","sampling_params":{"max_new_tokens":32,"temperature":0}}'
```

### GET /get_model_info

Unauthenticated. `{"model_path":<model name>,"model_type":<GGUF architecture>,
"max_total_num_tokens":<configured context>,"is_generation":true}`.

### GET /get_server_info

Unauthenticated. `{"model_path":…,"model_type":…,"version":"0.4.3-fllm-sglang"}`.


## Encoder classification, scoring and reranking

Convert a `BertForSequenceClassification`, `RobertaForSequenceClassification` or
`XLMRobertaForSequenceClassification` checkpoint, then serve it with `--embeddings`.
Classifier tensors, the BERT pooler or RoBERTa classification dense layer, label count
and `id2label` are stored in GGUF. BERT pairs use `[CLS] query [SEP] document [SEP]`
with document segment IDs of one; RoBERTa/XLM-R use `<s>query</s></s>document</s>` and
zero segment IDs. Inputs are neither truncated nor silently replaced.

The head operates on the unnormalized first hidden row, applies its dense projection
and tanh, then the classifier. One-label scores are sigmoid(logit); multiple-label
probabilities are softmax(logits). This postprocessing is the requested scoring
convention, not a claim that Transformers itself applies these activations to logits.
Regression and multi-label activation policies are not inferred from `problem_type`.

| POST route | Request | Response |
| --- | --- | --- |
| `/v1/rerank`, `/rerank` | `model?`, `query`, `documents`, `top_n?`, `return_documents?` | `results[{index,relevance_score,document?}]`, `usage`, `meta` |
| `/v1/score` | `model?`, `text_1`, `text_2` | `data[{index,object:"score",score}]`, `usage` |
| `/classify` | `model?`, `input` | `data[{index,label,probs,num_classes}]`, `usage` |
| `/pooling` | `model?`, `input`, `pooling?` | `data[{index,data}]`, `usage` |

Rerank accepts 1..256 strings or objects with a string `text` field. Additional object
fields are preserved when `return_documents: true`; strings return `{text: ...}`.
Results sort by descending relevance and by original index for ties. `top_n` must be
positive and is capped at the document count; omission returns all documents.
Rerank and score require a one-label head. Score accepts strings or batches of at most
32 strings on either side; a singleton broadcasts, otherwise lengths must match.
Classify and pooling accept one string or up to 32 strings. Pooling returns the same
normalized cls/mean/last vector as the embedding route; no classifier is required.

Each string is limited to 65536 bytes, each sequence to model context, and a request
to 32768 total input tokens. The existing encoder 2 MiB body limit, Bearer authentication
and single-request admission permit apply. Blocking compute processes a ragged batch
in the encoder Rayon pool, without padding tokens or cross-sequence attention.
Rerank errors use `{message: ...}`; score/classify/pooling retain the OpenAI error object,
including invalid-JSON and oversized-body responses. Unsupported decoder task routes
return 501 after authentication. Decoder-based Qwen3 reranking is not implemented:
its yes/no-logit and model-specific template contract needs a separate worker path.

`usage.prompt_tokens` counts actual pair input tokens, including query copies and
special separators; `total_tokens` is the same. `meta.api_version.version` is `"2"`
for the Cohere-style envelope. `meta.billed_units.search_units` is zero because the
local server does not bill searches; input token counts are also in that envelope.
The response/request subset includes Jina/vLLM document objects and return_documents,
not every vendor option (`max_tokens_per_doc`, priority, image ranking, calibration).

Verifier fixtures (commands for the external checker; not executed during this change):

```sh
python scripts/hf_golden.py bert_classifier_1 /tmp/bert-one
python scripts/hf_golden.py bert_classifier_3 /tmp/bert-three
python scripts/hf_golden.py xlm_roberta_classifier_1 /tmp/xlm-one
fllm-rs convert /tmp/bert-one /tmp/bert-one.gguf --outtype f32
python scripts/verify_encoder.py --binary target/release/fllm-rs \
  --model /tmp/bert-one.gguf --hf-reference /tmp/bert-one
```

The checker loads only the supplied local Transformers checkpoint, compares probabilities
at relative error below 2e-3 and matching argmax, then checks broadcasting, rerank order,
document preservation, authentication and validation. It can use `--url` for an already
running encoder. The small classification fixtures have 64 hidden units and three layers.

## Extraction models

A GLiNER2 span checkpoint (`fastino/gliner2-base-v1`, `fastino/GLiNER2.5-Decide` and compatible fine-tunes) is loaded
directly from safetensors and served on the CPU:

```shell
fllm-rs --model fastino/gliner2-base-v1 --port 8000
```

The same reference works as a local checkpoint directory containing `config.json`, `encoder_config/config.json`,
`model.safetensors` and `tokenizer.json`. Only the span architecture is supported; boundary checkpoints are rejected
by name. Extraction models run on the CPU: `--device cuda` (or another card) is refused for this model part with a
clear message and the model runs on the CPU, so `serve --device cuda` keeps working for the language model side.
The kind of a Hub reference is decided from its `config.json` before anything is downloaded beyond that file: only
`model_type` `extractor`/`gliner2` with architecture `span` takes this path, every other repository (ordinary
safetensors checkpoint, GGUF repository, `:QUANT` or file reference, offline without a cached snapshot) follows the
ordinary import path with its own messages. Weights are FP32 by default; `FLLM_EXTRACT_WEIGHTS=bf16` stores the
projections as BF16 (about half the bytes read) at a measured quality cost (worst probability difference 9.9e-3
over the 48 parity cases, 7 cases outside the 0.002 strict bound) and no speed gain on the measurement machine,
so it stays an explicit option. A client that disconnects cancels its request: this is checked between
texts, chunks and encoder layers.

The texts of all open requests are computed in turn. A text that is alone uses every thread; as soon as several are
open each thread computes a text of its own, and a new request gets the next thread that is free. A short request
beside a batch of 24 long texts took 0.63 s (0.03 s alone; `gliner2-base-v1`, 4 threads). `--threads` is the
number of cores in use in both cases. On shutdown (SIGTERM or Ctrl-C) new requests and those with texts still waiting
get a 503, and texts that are being computed have one second to finish.

`POST /v1/extract` takes a text (or a list of texts) and a schema. The schema follows the GLiNER2 package
(`Schema.from_dict`): `entities`, `structures`, `relations`, `classifications` and `entity_attributes`. Unknown keys
are errors, as in the package.

```shell
curl http://127.0.0.1:8000/v1/extract -H 'Content-Type: application/json' -d '{
  "text": "Alice Smith works for Acme Corp. The Widget Pro costs 19.99 dollars.",
  "schema": {
    "entities": {"person": "a person's full name", "organization": "a company or organization name"},
    "structures": {"product": {"fields": [{"name": "name", "dtype": "str"}, {"name": "price"}]}},
    "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}],
    "relations": ["works_for"]
  }
}'
```

Each span is returned as `{"text", "confidence", "start", "end"}` where `confidence` is the span probability and
`start`/`end` are character offsets into the input text (Unicode scalar indices, end exclusive). The response is
`{"object": "list", "model", "data": [<one result per text>], "usage"}`, mirroring the Python package's
`extract(include_confidence=True, include_spans=True)` payload: entities under `entities`, structures as a list of
records, relations under `relation_extraction`, classifications as the winning label (or, with `multi_label`, the
labels at or above `cls_threshold`, highest first when `top_k` is set).

Request options: `threshold` (default 0.5, per entity/field/relation `threshold` wins),
`overlap_policy` (`allow`, `nested`, `flat`/`disallow`, `longest`; default is the package's confidence-first greedy
non-overlap rule per field), `chunk_size` (default 384 words) and `chunk_overlap` (default 64 words). A batch is a
JSON array under `text`; at most 32 texts (`FLLM_EXTRACT_MAX_INPUTS`) of at most 200000 characters
(`FLLM_EXTRACT_MAX_CHARS`) per request.

Long texts are handled with overlapping word windows: when the encoded prompt would exceed the model context (512
tokens for these checkpoints), the text is split into windows of `chunk_size` words with `chunk_overlap` words shared
between neighbours, each window is extracted on its own (truncated to `chunk_size` words as in the package), and
the chunk results are merged back to document offsets: spans are resolved with `overlap_policy` (default
`disallow` for the merge), structure instances are deduplicated on a confidence-insensitive key and then merged
field by field. A window whose encoding still exceeds the context (dense scripts such as CJK, long identifiers)
is subdivided at word boundaries until it fits; only a single word that with the schema prompt already exceeds
the context is an error, and it names the limit. (The Python package's plain `extract()` instead runs one
over-long sequence and silently loses every span past its first window; this server returns the chunked result,
matching the package's `extract_long()`.)

`usage.prompt_tokens` counts encoded subword tokens over all encoder calls of the request (schema prompt per
call, choices prefix and chunk overlaps included), so a long text counts more than its words.

Speed against the gliner2 package on the same machine (Core Ultra 5 235U, release build, alternating runs, median of
five, both sides with the same number of threads; the schema has three entity types and one structure). Other programs
used the machine at the same time, so single runs differ by up to a third from the median:

| model | threads | request | fLLM (s) | gliner2 package (s) | factor |
|---|---|---|---|---|---|
| gliner2-base-v1 | 1 | one short text | 0.40 | 0.91 | 2.2 |
| gliner2-base-v1 | 1 | one text of about 450 tokens | 2.34 | 3.54 | 1.5 |
| gliner2-base-v1 | 1 | 32 short texts | 8.74 | 28.20 | 3.2 |
| gliner2-base-v1 | 4 | one short text | 0.06 | 0.22 | 3.6 |
| gliner2-base-v1 | 4 | one text of about 450 tokens | 0.56 | 1.19 | 2.1 |
| gliner2-base-v1 | 4 | 32 short texts | 2.19 | 7.22 | 3.3 |
| gliner2-base-v1 | 8 | one short text | 0.05 | 0.13 | 2.8 |
| gliner2-base-v1 | 8 | one text of about 450 tokens | 0.51 | 0.91 | 1.8 |
| gliner2-base-v1 | 8 | 32 short texts | 1.69 | 5.80 | 3.4 |
| GLiNER2.5-Decide | 1 | one short text | 0.41 | 0.98 | 2.4 |
| GLiNER2.5-Decide | 1 | one text of about 450 tokens | 4.13 | 5.24 | 1.3 |
| GLiNER2.5-Decide | 1 | 32 short texts | 13.75 | 31.91 | 2.3 |
| GLiNER2.5-Decide | 4 | one short text | 0.18 | 0.72 | 4.0 |
| GLiNER2.5-Decide | 4 | one text of about 450 tokens | 2.23 | 3.83 | 1.7 |
| GLiNER2.5-Decide | 4 | 32 short texts | 6.89 | 24.17 | 3.5 |
| GLiNER2.5-Decide | 8 | one short text | 0.12 | 0.42 | 3.4 |
| GLiNER2.5-Decide | 8 | one text of about 450 tokens | 1.77 | 2.76 | 1.6 |
| GLiNER2.5-Decide | 8 | 32 short texts | 5.77 | 19.14 | 3.3 |

The extraction server also answers `GET /health` and `GET /v1/health` (`{"status":"ok","engine":"fllm-rust","architecture":"gliner2-span"}`),
`GET /ready`, `GET /v1/models` and `GET /metrics` (Prometheus series of the shared metrics registry plus
`fllm_worker_panics_total`). `POST /v1/chat/completions` and `POST /v1/completions` answer 501 with a pointer to
`/v1/extract`: this model does not generate text. A panic inside the pipeline is caught by the extraction worker
and answered as 500 for that request; the server keeps serving. The results of a batch have the order of its texts.

`POST /v1/systemone` also works on these models: each question becomes one classification head over the `state`
(`choice` and `score` use a softmax over the options, `noul` returns the probability of the `true` option). The
request and answer shape is the one in [Decision models](#decision-models). This is how `GLiNER2.5-Decide` is used:
its classifications are the decisions.

## Decision models

A decision model ("System One" model) reads a `state` and answers typed questions about it with probabilities; it writes no text. Load
its GGUF like any other model (`fllm-rs --model decider.gguf`); the start log names the kind. `POST /v1/systemone`:

```shell
curl http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "I was charged twice for my order last week and nobody has replied.",
  "questions": {
    "route":   {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": null, "shipping": null}},
    "angry":   {"type": "noul", "instructions": "Is the customer angry?"},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today"]}
  }
}'
```

| `type` | `criteria` | Answer |
| --- | --- | --- |
| `choice` | object: option to description (or `null`) | `choice`, `probabilities`, `confidence` |
| `score` | array of 2 to 10 level descriptions, lowest first | `score` (expected level), `legend`, `probabilities`, `confidence` |
| `noul` | optional object describing `true` and `false` | `noul`: the probability of yes |

`state`, `instructions` and descriptions can be text or JSON. The reply is `{model, answers, usage}`. The probabilities use the temperatures
stored in the file. `usage.input_tokens` counts the prompts of all questions, `input_tokens_details.cached_tokens` what the prefix cache
answered: a `state` shared by several questions is computed once.

Supported values of `<arch>.decision.type`: `openjev`, `lev`, `nimble`, `pplx-decider`, `lfm2-d1`, `h2o-lightning`, `kev`. `kev`
scores hidden states instead of label tokens. Other kinds answer `501`
and name the kind. Images and audio are not supported yet. Special tokens written in the input stay text.
