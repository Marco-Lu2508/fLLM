# Block diffusion language models

## What you get

| Model | Text against the reference | Speed on this CPU (bf16, greedy) | Refused |
| --- | --- | --- | --- |
| SDAR-1.7B (`sdar`), diffusion mode | 12 of 12 texts equal to the official loop run in FP32 on the same BF16 weights (largest confidence difference 0.011; two prompts take a different commit order where a confidence sits within 0.004 of the threshold or its neighbour, the text still converges) | about 7 tokens/s against about 10.5 for one token per pass with the same-shape Qwen3-1.7B (see Speed) | autoregressive mode, beam search, `n > 1`/`best_of`, logprobs (incl. prompt logprobs), grammar and forced tools, penalties/DRY/mirostat/min-p/typical-p, logit bias, allowed/bad words, `min_tokens`, `ignore_eos`, stop token ids, images |
| Nemotron-Labs-Diffusion-3B/8B (`nemotron_labs_diffusion`) | tiny-model logits match the reference files (all rows, 1e-4); greedy self-speculation equals its autoregressive text | block 32 amortises the weight read over up to 32 rows per pass; measured on the card job | self-speculation is Nemotron-only; the diffusion-mode refusals above (Nemotron can drop to `autoregressive` for them) |
| SDAR-MoE (`sdar_moe`) | same loop as SDAR over the MoE backbone | as SDAR | as SDAR |
| DiffusionGemma (`diffusion_gemma`) | refused at load with the reason (separate encoder/decoder towers, self-conditioning, two layer-output scales) | - | every request |

On a CPU, block diffusion does not pay at the reference threshold: SDAR-1.7B needs 294 tokens in 301 reference
passes (0.98 tokens per pass, prompt and store passes included), so at 4 rows a diffusion pass would have to
cost no more than a one-token pass for diffusion to win, and a 4-row pass reads the same weights as a 1-row
pass (see Speed below). Use diffusion where the reference semantics matter (SDAR has no other published
mode); on a GPU, where a wide pass shares the weight read, the same pass count can win.

A stop token ends the reply wherever it sits in its block, the last position included, and the tokens after
it in that block are not emitted. That is the reference rule: `generate_ref.py` checks its stopping tokens
after each block and cuts the text there, and LMDeploy stops at the end token the same way; positions after
the end token are never read again. Two prompts (2 and 3 of the twelve) take a different commit order than
the FP32 reference at one pass each: a confidence lies 0.002-0.004 from the 0.9 threshold (prompt 2,
position 2: 0.89838 in the reference, 0.90135 here) or the two best confidences lie 0.004 apart (prompt 3),
so BF16 rounding flips which positions commit first. The emitted text still converges to the reference text
on both.

Ordinary language models produce one token per forward pass. Block diffusion models produce a whole block of
tokens in a few passes: finished blocks stay in the KV cache as clean context, the current block starts as mask
tokens, attention inside the block goes both ways and backwards only to finished blocks, every pass predicts all
positions, a sampler decides which positions are kept, and its KV is stored once so it is in place for later
blocks (joined with the next block's first pass for SDAR). A stop token inside a block cuts the text there.

## Models

| Model | Architecture (GGUF / checkpoint) | Block | Noise state | Modes in fLLM |
| --- | --- | --- | --- | --- |
| nvidia/Nemotron-Labs-Diffusion-3B, -8B | `nemotron_labs_diffusion` (backbone `ministral3`) | 32 | mask token 100 | autoregressive, diffusion, self-speculation |
| JetLM/SDAR-1.7B-Chat (and -b8/-b16/-b32/-b64) | `sdar` (Qwen3 shape) | 4 (JetEngine default) | mask token 151669 | diffusion only (autoregressive refused, see below) |
| JetLM/SDAR-30B-A3B-Chat | `sdar_moe` | 4 | mask token 151669 | diffusion only |
| google/diffusiongemma-26B-A4B-it | `diffusion_gemma` (GGUF `diffusion-gemma`) | canvas 256 | uniform random tokens | refused at load (see Limits) |

Block placement follows each reference exactly:

* SDAR (`generate_ref.py`): blocks lie on absolute multiples of 4; the prompt blocks are read with block
  attention; the prompt tail that does not fill a block is the fixed beginning of the first generated block; the
  finished block is stored with block attention; commits follow `low_confidence_dynamic` (every position above
  the threshold when there are at least the scheduled number, otherwise the scheduled number of best positions).
  Top-k keeps tied maxima (`torch.topk` threshold semantics), so a tied row splits its probability mass.
Greedy confidence is the chosen token's probability under the plain (unfiltered, temperature 1) softmax, with
the token itself the argmax: LMDeploy's `_get_scores` (softmax of the unfiltered logits, gathered at the chosen
token; `do_sample=False` takes the most likely one) and Nemotron's `_get_transfer_index` (`p = softmax(logits)`,
confidence gathered at the sampled token) both do exactly this. Filtering with top_k 1 first would make every
greedy confidence 1.0 and the threshold meaningless. For sampled requests fLLM keeps the SDAR `generate.py`
rule: the token is drawn from the filtered distribution (temperature, top-k with ties kept, top-p) and committed
by its probability under that same filtered distribution (`x0_p`). With SDAR's model defaults (top_k 20,
top_p 0.95, temperature 0.6) the nucleus concentrates the mass, so sampled confidences run higher and more
positions pass a fixed threshold on the first pass than under the unfiltered rule LMDeploy uses; with no filters
set the two coincide.

* Nemotron-Labs-Diffusion (`generate`): causal prompt prefill; the causal pass after every block yields the seed
  token at position 0 of the next block; the seed is also a generated token (it is emitted, counted and
  stop-checked before its block opens, and it does not advance the context itself); blocks always run at the
  full block size (the official code requires `max_new_tokens` to be a multiple of the block length, and a
  shorter last block can change the text because its rows see a shorter block than the reference sees; the
  emitted part is cut to the remaining length instead); a block stops early once its end token is committed
  with nothing open before it; with a threshold the best position is always taken. The published example uses
  threshold 0.9. Self-speculation (`linear_spec_generate`) defaults to threshold 0.0: one bidirectional pass
  fills the whole draft, then one causal pass verifies it; an explicit threshold above 0 commits the positions
  at or above it with forced progress at the best position, as in the official code.

The GGUF layouts in the wild were read from the files themselves (headers over range requests):

* Nemotron-Labs-Diffusion GGUFs are llama.cpp `dream` files (32 heads, 8 KV heads, head dim 128, YaRN rope
  theta 1e9, factor 16). fLLM views them as `ministral3` plus diffusion metadata.
* DiffusionGemma GGUFs (`unsloth/diffusiongemma-26B-A4B-it-GGUF`) store one Gemma 4 text stack plus
  `self_cond_*` tensors and `diffusion.canvas_length` / `diffusion.eb_*` sampler settings. The reference also
  has separate encoder and decoder towers, feeds the softmax of the previous pass through the self-conditioning
  weights into the next pass, and uses two layer-output scales (`enc_layer_output_scale` for the encoder pass,
  `layer_output_scale` for the canvas pass). The single causal graph cannot express that, so DiffusionGemma is
  refused with that reason instead of running with part of its weights ignored; checkpoint conversion refuses
  the same way.

Checkpoint import (safetensors) covers `nemotron_labs_diffusion`, `sdar` and `sdar_moe`; `diffusion_gemma`
conversion is refused (above). The Nemotron `linear_spec_lora` adapter folder is not imported: there is no
per-pass LoRA switch in the decoder (the existing LoRA path merges an adapter into a new GGUF with
`merge-lora`, which changes every pass including the verify pass and would break the identity between
self-speculation and autoregressive text), so using the adapter would need a draft-only weight set or a
switchable low-rank term in the projection kernels. The model card reports a higher acceptance length with
the adapter but no number that can be checked here, so it is left out rather than approximated.

## Settings

No extra flag is needed: every generation route works with these models (OpenAI chat/completions, Anthropic
messages, Responses, Ollama chat/generate, SGLang/TGI generate, llama.cpp completion/infill, batches). One
central admission decides the path for all of them: a diffusion request runs the block loop, an explicit
Nemotron `autoregressive` runs the ordinary scheduler, and a route that never resolved a diffusion request
(the decision head's read path) refuses a diffusion model with 400 instead of decoding causally. Defaults
come from the model; a request field wins over a start flag, which wins over the model default. Model sampling
defaults (for example SDAR's `generation_config.json` top_p 0.95, top_k 20) are honoured per position and
never refuse a normal request. The tokenizer is parsed once at server start; the stop-string decoder built
from it is created lazily on the first request that carries stop strings and reused afterwards.

Start options (`fllm-rs serve`):

| Flag | Meaning |
| --- | --- |
| `--diffusion-mode autoregressive\|diffusion\|self_speculation` | Decoding mode for the server |
| `--diffusion-max-passes N` | Maximum denoising passes per block (at least 1; 0 is refused at start and as a request field) |
| `--diffusion-threshold F` | Confidence threshold of a pass (0 to 1) |

Request fields (on the OpenAI routes): `diffusion_mode`, `diffusion_max_passes` (at least 1; 0 is refused),
`diffusion_threshold`.

Modes:

* `autoregressive` (Nemotron only; the Nemotron default): one token per pass through the ordinary scheduler
  path, with every sampler feature (prefix cache, stop strings, grammar, logprobs, `n`, seed, usage) and a speed
  that does not depend on the text. A request field or `--diffusion-mode` selects the other modes. For SDAR and DiffusionGemma it is
  refused: the references publish only the block-diffusion loop.
* `diffusion` (the SDAR default): masked-block decoding. Each pass commits by the family rule above.
  Top-k and top-p are the draw filters; the confidence is as described above (unfiltered softmax when greedy,
  filtered probability when sampled).
* `self_speculation` (Nemotron only): the same weights draft a block under bidirectional attention and verify it
  causally (the verify pass runs with batch-invariant kernels); the longest matching prefix plus one bonus token
  is kept. The draft uses threshold 0.0 by default (one pass), or the request's threshold when one is set.
  Verification samples at the request temperature exactly as the official `linear_spec_generate` does
  (softmax of the verify logits over the temperature, argmax when greedy), so sampled self-speculation honours
  the temperature and greedy self-speculation returns exactly the autoregressive text, seed included.

Metrics: the reply `timings` object carries `diffusion_passes` (prefill, denoising and joined-store passes; no
store pass runs after the last block or a stop token), `diffusion_committed_tokens` and
`diffusion_tokens_per_pass`, on streamed and non-streamed replies alike (the counters ride the finish event,
so a cancelled request leaves nothing behind). Streaming sends finished blocks as they commit. With
`FLLM_DIFF_TRACE_OUT` set (read once at start), the timings also carry `diffusion_trace`, the greedy
argmax/confidence of every pass for reference comparisons; without it, no second softmax is computed.
With `FLLM_DIFF_PROFILE` set (read once at start), each diffusion round prints its forward and sampler
milliseconds per pass to stderr. A greedy pass returns the best token and its plain-softmax probability per
open row (`argmax_prob_rows`, on the card with CUDA) instead of the logits; the f32 sum of the probability is
reduced in another order than on the host, so it can differ in the last bits. Backends without the operation
(HIP, Metal, Vulkan and the others) return the logits of the same pass and the host computes both. Sampled
requests keep the host path: the device sampler does not return the filtered probability the commit rule needs.
A greedy verify pass in self-speculation needs only the best token per row.
The first text of an answer comes with the first finished block: in diffusion mode the time to the first token
is the prompt plus all passes of one block (20 to 31 passes of Nemotron on the T4).
Diffusion passes run without the batch-invariant kernels; only the self-speculation verify pass enters that
guard. A client that disconnects, a request timeout (answered 408 from its finish event, like a scheduler
timeout) and a full output buffer all cancel the
diffusion request and free its KV table, and `/metrics` counts diffusion requests as running/waiting.
On SIGTERM or Ctrl-C diffusion requests in flight finish like all others, for up to `--shutdown-grace` seconds. A
finished or failed request that produced no token still ends its stream: streamed replies end with an
error event on failure (and `[DONE]` on a clean empty finish), non-streamed replies with an error.
Inputs are checked before the batch runs (prompt tokens inside the vocabulary, no mask token in an SDAR prompt);
a batch that still fails is rerun member by member so only the guilty request ends, with no token sent for it.
A request that can never fit the KV pool is refused at submission; waiting requests are admitted in submission
order and a request that does not fit stops admission for that round, so a large request cannot starve.
Requests without a seed derive one from their sequence id, like the ordinary path, so sampled answers differ.
Batching cuts only at block boundaries: a prompt prefill chunk never ends inside a block (its rows see
the whole block), a step fills whole jobs in order, and `--max-batched-tokens` below one joined block
(block plus the previous block's store rows; 8 for SDAR, 32 for Nemotron) is refused at start with the
reason instead of splitting a block or silently running oversize passes.

## What is refused

Block diffusion cannot honour these; the request is refused with the reason named:

* grammar-constrained output (`grammar`, `response_format` other than text, forced tool calls),
* tools (`tools`/`functions` declared; a call would come back as ordinary content text, so the request
  is refused instead; Nemotron `autoregressive` takes the ordinary path and returns `tool_calls`),
* `logprobs`, `prompt_logprobs`, and `echo` combined with logprobs (including the route spellings
  `return_logprob` on `/generate`, `n_probs` on `/completion` and top-logprobs on `/generate_stream`),
  `n` and `best_of` on every route (SGLang `sampling_params.n` included),
* a draft model (`draft_model`), beam search (`use_beam_search`), `best_of`, `n > 1`,
* in diffusion modes: repetition/presence/frequency penalties, mirostat, DRY, min-p/typical-p (they need a
  per-token history the block loop does not keep; Nemotron users can use `diffusion_mode=autoregressive`),
* in diffusion modes: `logit_bias`, `allowed_token_ids`, `bad_words`, `min_tokens`, `ignore_eos`,
  `stop_token_ids`, `id_slot`, decision-head read tokens,
* image input for every family,
* `autoregressive` for SDAR, `self_speculation` for any family but Nemotron-Labs-Diffusion,
* DiffusionGemma at load (see Limits).

Honoured in diffusion mode: temperature, top-k, top-p, seed, stop strings, `max_tokens`, streaming, usage,
`cache_salt` (it keys the prefix-cache chain, so salted requests never share blocks).
The prefix cache works for finished blocks of models whose blocks fit into a cache block (16 tokens; SDAR-b32 and b64 do not): whole KV blocks of prompt plus committed text are registered
as their store pass completes, and the next request of the same conversation reuses them (the reply
`usage` then reports them as `cached_tokens`); a block whose store pass has not run is never registered.
Without effect on the text: `priority` (admission order only), `speculative` (no draft exists),
`logprobs_processed` (meaningless without logprobs), `echo` without logprobs (the reply prepends it).
`timeout` is enforced like the scheduler deadlines and answers 408.

On a backend without paged attention, a diffusion request is refused at submission naming the CPU backend;
visible-length attention itself runs through the paged kernel on every backend that has one (CPU, CUDA with
f16 or q8 KV, Vulkan, Metal, wgpu, SYCL), ALiBi layers excepted (their offset needs the row position).

## Speed: the floor per block

One block costs `passes` forward passes over the block rows. Each pass reads the weights once for all positions
of the block (the floor is passes x one-pass cost; finished blocks are never recomputed, and the SDAR store
pass is joined with the next block's first pass: 8 rows in one forward, the finished rows write their KV with
block attention and the masked rows see them; no store pass runs after the last block or a stop token).

On this CPU, block diffusion at the reference threshold is slower than one token per pass for the same
weights (about 7 against about 10.5 tokens/s for SDAR-1.7B below): choose the block loop for its
semantics (SDAR publishes no other mode), not for speed on a CPU. The budget per committed token:

| token source | rows computed per committed token | floor |
| --- | --- | --- |
| ordinary one-token pass | 1 row per token | one weight read per token (4.08 GB for SDAR-1.7B BF16) |
| SDAR diffusion, reference counting | 301 passes for 294 tokens: about 4 rows x 301 / 294 = 4.1 rows per token | one weight read per pass is the floor; a pass cannot cost less than the 1-row pass that reads the same weights |
| SDAR diffusion, fLLM counting (joined store) | 258 passes for 294 tokens: about 3.5 rows per token (8-row joined passes included) | same floor; the joined store saves passes, it does not save rows |
| Nemotron diffusion (block 32) | one 32-row pass per block in the best case; the seed pass adds its rows | diffusion wins only when several tokens commit per pass |

So at the reference threshold (0.98 tokens per pass) concurrent rows cannot pay back the extra passes on
hardware where a pass is bandwidth-bound: 4 rows per pass cost the same weight read as 1 row, and 301
passes read the weights 301 times for 294 tokens against 294 times for one token per pass.

Measured on SDAR-1.7B (8 threads, this machine; `FLLM_RUST_PROFILE`, best lines in a quiet slot; the far build
machine has 6 cores and no VNNI, so absolute times there differ):

| rows | BF16 pass | Q4_K_M pass | floor (BF16 4.08 GB / 20 GB/s read, 243 GFLOP/s at 8 threads) |
| --- | --- | --- | --- |
| 1 | 95 ms | not measured | bandwidth 204 ms at 20 GB/s shared rate; the measured 95 ms is the quiet-slot rate |
| 4 | 127 ms (down 76, head 22, qkv 17, out 9, attention 1.3) | 60 ms (down 34, head 12, qkv 8, out 4, attention 1.3) | max(204 ms shared-rate, compute) |
| 8 | 148 ms (down 85, head 22, qkv 19, out 10, attention 2.4) | 93 ms (down 57, head 12, qkv 13, out 7, attention 2.0) | max(204 ms, compute) |

(Q4_K_M reads about 1.1 GB, so its bandwidth floor at the shared rate is about 55 ms; the measured 60 ms at
4 rows is at that floor. Before the tiled visible-length attention, Q4_K_M took about 540 ms per 4-row pass
through the scalar attention; the tiled kernel now takes a visible length per row (all rows of a block share
one), so block passes run the tiled path.)

Against one token per pass (1-row BF16 at 95 ms): diffusion at 4 rows and 127 ms per pass with 1.14 tokens per
pass (fLLM counting) gives about 111 ms per token, slower than one token per pass; at the reference counting
(0.98 tokens per pass) about 130 ms per token. On Q4_K_M the 4-row pass at 60 ms with the same pass count
gives about 53 ms per token against a 1-row Q4 pass of about 25 ms (bandwidth floor), still slower. On a GPU
card the arithmetic depends on the wide-pass time: at the T4 floor (320 GB/s, 20 TFLOP/s sustained) a 4-row
BF16 pass of the 1.7B weights (4.08 GB) floors at about 13 ms by bandwidth and a 1-row pass at the same 13 ms,
so 0.98 tokens per pass cannot beat one token per pass there either unless the wide pass is cheaper than the
single-row pass (it is not; it reads the same weights) or the block is wider (Nemotron block 32: one 32-row
pass floors at max(6.2 GB / 320 GB/s = 19 ms, compute) against 32 one-row passes at 19 ms each, so diffusion
wins when it commits several tokens per pass). The measured tokens per second on this CPU (quiet slot, BF16,
greedy) are about 7 (4-row passes at 127 ms, 1.14 tokens per pass counting joined stores) against about 10.5
for one token per pass at 95 ms.

The Colab card job (`scripts/colab/diffusion_lm_job.py`) carries the GPU floor per pass beside each speed: Nemotron-Labs-Diffusion-3B
in all modes, tokens per pass and per second, the official Python code on the same
card (its `generate` with threshold 0.9 and temperature 0, where the confidence is the plain softmax of the
sampled token, and its `linear_spec_generate` for self-speculation), and plain one-token-per-pass fLLM as the
number to beat. A missing official reference is reported as NOT COMPARED, never as 0 equal. The first
different token is printed with the two best tokens of the reference; a difference between exactly these two, less
than 0.02 apart, counts as a near tie.

Measured on a Tesla T4 (256 tokens, temperature 0, tokens per second including the prompt, one run each):

| Model and mode | story | explanation | counting | ms per pass |
|---|---|---|---|---|
| Nemotron 3B, autoregressive | 33.0 | 33.5 | 34.3 | 29 to 30 |
| Nemotron 3B, diffusion | 24.2 | 27.0 | 114.3 | 44 to 48 |
| Nemotron 3B, self-speculation | 27.4 | 42.9 | 191.2 | 46 |
| SDAR 1.7B, diffusion | 62.9 | 65.6 | 176.0 | 17 to 19 |
| Qwen3 1.7B, one token per pass | 75.9 | 75.4 | 75.3 | 13 |

Self-speculation pays for text that is easy to predict (lists, code, repetitions) and costs up to a fifth for free
prose. The calculated floor of a Nemotron pass is 19 ms and of an SDAR pass 13 ms.

Answers against the official code on the same card: Nemotron gives the same tokens for 4 of 5 questions in each
mode, with the same number of passes. In the fifth the official autoregressive model gives both tokens the same
probability (0.488); the first difference in diffusion mode was not traced. Self-speculation repeats the
autoregressive answer of fLLM in all five. SDAR gives 11 of 12 texts of the FP32 reference; the twelfth starts to
differ at two near ties.

## Limits

* DiffusionGemma is refused at load: separate encoder/decoder towers, self-conditioning between passes
  (`self_cond_pre_norm/gate/up/down` feeding the softmax of the previous pass into the next), two
  layer-output scales, a fixed 256-position canvas and sliding-window canvas attention cannot be expressed by
  the single causal graph. A model that runs with part of its weights ignored must not be offered, so the
  loader refuses the file with that reason instead of loading 26 GB and refusing every request.
* Nemotron `linear_spec_lora` adapter folders are not imported (see Models: no per-pass LoRA switch exists).
* The sampler interface (`rust/engine/src/diffusion_lm/sampler.rs`) is model-free and covers the LLaDA-style
  confidence samplers; Dream, LLaDA2, Basil and ZAYA1.5 are a later package and fit the same step function.
* CUDA visible-length attention reuses the paged kernel with the visible lengths as the row lengths (f16 and q8 KV).
