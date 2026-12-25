# Speculative decoding, sampling and scheduling

This page describes how fLLM speeds up decoding by proposing several tokens per step and verifying them with the target model,
which flags control it, when it helps, and how to measure it. It also covers the device sampler and the scheduler options that
were added with it. Test levels are stated per feature in [changes/spec.md](changes/spec.md).

## What is implemented

| `--speculative` | Draft source | Needs | Runs on |
|---|---|---|---|
| `off` | none | | |
| `ngram` (or a number, the older syntax) | longest earlier match of the conversation's last tokens (prompt lookup) | nothing | every backend |
| `suffix` | longest match across the whole conversation and a cache of recent generations; follows the continuation most matches agree on | nothing | every backend |
| `draft` | a small model of the same tokenizer | `--speculative-model PATH_OR_HF` (or `--draft-model`) | the same device as the target, own KV pool |
| `mtp` | the NextN / MTP head of the checkpoint (DeepSeek-V2/V3, GLM-4 MoE, Qwen3.5, and Qwen3.8-Flash-Next, whose block is a hyper-connection layer like a trunk layer, in the file or in a separate sidecar named with `--mtp-file`), chained autoregressively over its own KV up to `--num-speculative-tokens` drafts (default 4), stopping after the first draft whose softmax confidence falls below `--spec-min-p` (default 0.5); the draft and plain sources share one policy (below) | a checkpoint with the head | CPU or CUDA (`--device cpu`, `auto` or `cuda`; the other backends are refused) |
| `eagle`, `eagle3`, `medusa` | | | not implemented: the flags are rejected with an explanation |

Other flags: `--num-speculative-tokens N` (1 to 32, the largest number of draft tokens per verification; default 5 for `ngram` and
`draft`, 6 for `suffix`, 10 for `suffix` on CUDA; for `mtp` it is the chain depth, default 4), `--speculative-min-match N` and `--speculative-cache-tokens N` (suffix source), `--speculative-window W`
(n-gram index window), `--spec-min-p P` (0 to 1, MTP chain confidence stop, default 0.5), `--lookup-max-t N` (1 to 32, the
longest lookup window the policy may take; without it the configured suffix length stands for suffix alone, and 12 with MTP) and
`--mtp-file PATH` (a separate Qwen3.8 NextN sidecar file; without it, `mtp-*.gguf` or `MTP/mtp-*.gguf` beside the model,
or the matching file of the model's Hub repository, is found automatically as a candidate: a found file is used only
when its architecture, hidden width, vocabulary and layer number fit this model - the MTP folder first, then Q8_0
before BF16 and the smaller ones - and the run continues without one when none fits; only a file named with `--mtp-file` is an error when it
does not fit). `FLLM_SPEC_ADAPTIVE=0` switches the adaptive draft length off (default on: every sequence shrinks and grows
its draft length between 1 and the configured maximum from its recent acceptance rate; under the draft policy it makes the
winning source draft its full available window instead). `FLLM_SPEC_POLICY=off` switches the draft
policy below off and restores the single-source behaviour; `FLLM_SPEC_FIXED_COSTS=ms,ms,...` fixes the policy's window prices
(round milliseconds of windows 1, 2, ... rows) so choices repeat exactly. Sampled requests with a seed always use fixed prices.

## Choosing the source per round (the draft policy)

Suffix lookup, a draft model and the MTP block can be attached together (`--speculative mtp --speculative suffix`, or a draft
model plus suffix); the scheduler's own n-gram lookup and the speculative heads stay exclusive. When the policy is on, every
round of every sequence picks between prompt lookup, the model source and plain decoding by expected committed tokens per
millisecond: lookup acceptance is learned in four match-length buckets (expected tokens `1 + q + ... + q^k`), model windows
carry the average tokens they committed, and the cost of each window size is a measured moving average (unmeasured sizes are
scaled from measured ones). Acceptance and rates are learned per sequence (one conversation's luck never prices another's
drafts; a new depth's expectation blends a prior that a few outcomes cannot erase), while costs and the plain-decoding price
are shared. The model source must beat plain decoding by a 3 percent margin, so near-equal rates do not flip every round;
lookup has no margin (a found proposal's search is already paid for, and its window size is chosen by the same prices) and
rests only when its measured rate falls below 0.9 times plain decoding; the model source rests below plain times
`(1 - margin)`. Every available source is probed again with one bounded-cost round after at most 32 rounds of its sequence
in which it was available without being chosen, so no source can switch itself off for the life of the process and
speculative decoding is never slower than plain for long on text where drafts do not pay. The MTP chain depth follows the
same prices (confidence-bucketed acceptance against measured window costs, on top of the `--spec-min-p` stop). The policy
only chooses which drafts are verified; the greedy output is unchanged. A draft also decides how many random numbers a sampled round
consumes, so requests with a seed do not use the measured times: they are priced with fixed relative window costs and learn only from
their own tokens, and the same seed gives the same text whatever the load of the machine. Adapted from Strata's draft policy (MIT, see
THIRD_PARTY.md); the advanced parts of that policy (cost learning stretches, lookup chained after an MTP window) are not
ported.

Measured on a CPU (Qwen2.5-0.5B-Instruct Q4_K_M, 4 threads, greedy, 200 tokens, output cache off, a fresh server per run, the
settings alternating with the order reversed every round, medians of six rounds on a shared host, tokens per second):

| Prompt | `--speculative off` | suffix, exact pass before the streaming kernels | suffix, exact pass now | suffix, `FLLM_SPEC_EXACT=0` |
|---|---|---|---|---|
| story | 52.2 | 51.2 | 49.4 | 53.2 |
| new code | 50.3 | 48.2 | 49.3 | 48.2 |
| edit given code | 49.9 | 67.1 | 89.8 | 106.3 |

So text that repeats is written 1.8 times as fast as without speculation. Where drafts do not help the medians lie between 0.95 and 1.00
of plain decoding, inside the spread of the single runs (46 to 71 tokens/s on the story). The text was that of plain decoding in all
exact runs; with `FLLM_SPEC_EXACT=0` the story and the new code came out differently. An earlier version of this table called the
default start of the server "plain". Suffix speculation is on by default there, so that table compared speculation with itself.

## On by default

`--speculative suffix` is the default on the processor, on CUDA and on the Vulkan / DirectX chips for models without recurrent layers
(`--speculative off` or `FLLM_SPECULATIVE_DEFAULT=off` keeps it away), and drafts are only proposed while at most two sequences run
(`FLLM_SPEC_MAX_RUNNING`, 0 = no limit): with more users the verification passes cost more than the accepted tokens save. Measured on
a Tesla T4 with Qwen2.5-0.5B Q4_K_M (greedy, 256 new tokens, the same text with and without in all three cases): text that repeats
309.6 -> 651.8 tokens/s, code 304.0 -> 441.2, a free story 303.3 -> 328.9; one request 306 -> 322 tokens/s, two at once 621 -> 898, eight at
once 1854 -> 1856 (four at once fell from 1146 to 994 in that run; the runs vary by about 10 %). Before the limit existed, lookup drafts
made four users 22 % and eight users 27 % slower in aggregate.

## Models with recurrent layers

**The suffix cache survives a restart.** With `FLLM_SUFFIX_DIR=<dir>` the finished generations are written to `<dir>/suffix-<model digest>.bin`
(the digest of the model file, so the token ids of one tokenizer are never read by another model) and read back at the next start. The
namespace (`cache_salt`) of every generation is kept, so a restart does not let one caller's text draft for another. The index is rebuilt
from the tokens, not stored. Measured on Qwen2.5-0.5B Q8_0 with the same question asked in two processes: the first drafted 18 tokens and
had 7 accepted (2.17 tokens per verification step, 3.00 s); the second, which restored the first one's answer, drafted 67 and had all 67
accepted (6.58 tokens per step, 1.63 s); a third process without a directory behaved like the first (2.17, 2.88 s). The text was the same in
all three. That is the best case (an identical question); a question that only resembles the first gains less, and that was not measured.
A hard kill loses the generations since the last write; the answers stay correct, the cache is only faster.

Prompt lookup (`ngram`), conversation lookup (`suffix`) and a draft model work with models that keep a recurrent state besides (or
instead of) a KV cache: Gated DeltaNet (Qwen3.5, Qwen3-Next, Qwen3.8-Flash-Next), Mamba 1 and 2 (also inside Jamba, Falcon-H1,
Nemotron-H, Granite-hybrid), Zamba2, LFM2 short convolutions, Kimi Delta Attention and RWKV 6 / 7. A rejected draft token has already
been folded into such a state, and unlike a KV cache it cannot be cut back to a shorter length. So the engine copies the state of the
sequence before every verification pass (`RustDecoder::snapshot_state`); when draft tokens are rejected it puts the copy back
(`restore_state`) and runs the verified token and the accepted draft tokens through the layers once more. The sequence ends up exactly
where plain decoding would have it. A pass whose draft is accepted completely needs no restore. For Qwen3.8-Flash-Next the copy also
holds the n-gram ids and convolution histories and the token-indexer keys, which live next to the layer states.

The alternative, a checkpoint of the state after every token of the verification pass, avoids the second run, but it needs a
state copy per draft token inside the kernels. The host DeltaNet layers do it (`RustDecoder::want_step_checkpoints`): when every
recurrent layer of the model is one of them and the model runs on the CPU, the pass folds its run up to each possible accepted
length, keeps a copy there (buffers reused between steps, the copy runs on the decode threads), and a rejection puts back the copy
at the accepted length (`restore_step_checkpoint`) with no second run. On Bonsai-2.5-27B (Qwen3.5 layout, `--speculative mtp`, i9-13900H)
a step after a rejection went from about 350 ms (verification plus the second run) to about 170 ms. Every other layer kind and every
device keeps the copy before the pass, which is the same code for every layer kind and every device.

A draft model with recurrent layers keeps its own copy of the state taken before its draft tokens and goes back to it, or starts over
when the history changed earlier.

What this costs: one state copy per verification pass, on the processor a memory copy, on a graphics card a download of the state
buffer with a synchronisation. For a big hybrid model the state is tens of megabytes, so lookup speculation can be slower than plain
decoding when the drafts are rarely right. Because that has not been measured on real models, conversation lookup stays **off by
default** for models with recurrent layers (`--speculative suffix` turns it on), and the Studio offers all choices except
multi-token prediction.

Multi-token prediction (`mtp`) works for Qwen3.5 / Qwen3.5-MoE files with a NextN block (llama.cpp layout: the layer under
`blk.N`, `eh_proj`, `enorm`, `hnorm` and `shared_head_norm` under `blk.N.nextn`; the trunk stops before block N). The block is a full
attention layer, so only the target's state is rolled back. The block now chains: each further draft runs the block on the
previous draft token and the block's own output hidden row, up to the configured depth, and stops after the first draft
whose confidence falls below `--spec-min-p`. Its own KV past the committed cells is dropped on a rejection (the next
committed warmup overwrites those slots). Bonsai-2.5-27B PQ2_0 on an i9-13900H: 82 % of the drafts accepted, 7.2
tokens/s against 6.5 without speculation (one draft per round, the earlier measurement). On the smallest file that
carries the block, Qwen3.5-0.8B converted from its checkpoint (no published GGUF carries `nextn` tensors; the
converter appends them from `mtp.*`), measured alternating on this CPU (4 threads, greedy, 200 tokens, policy off
for the acceptance read): depth 1 accepts 53 % (prose) to 64 % (code) of its drafts, chained depth 4 accepts
22 to 30 % overall (about 2.2 tokens per verification step on code), and the greedy text is plain decoding's.
It is still slower than plain decoding (28 to 30 tokens/s against 37 to 47 at depths 1 to 4): a window of 5 rows costs about 3.5 plain
steps, so even drafts that are always right would gain only 1.4 times. The policy notices that, tries the block a few times per answer
and stays near the plain speed. Convert such checkpoints again if they were converted before this version: the norms of the block missed
an offset, and no draft was ever accepted.
Not available for these models: `n > 1` / forked sequences. A Qwen3.8-Flash-Next file
(`qwen4exp`, presented as `qwen35moe`) keeps its NextN block out of the trunk; the block itself runs as a
hyper-connection layer (its streams persist across chained drafts), from the file or from a separate sidecar
(`--mtp-file`, or `mtp-*.gguf` / `MTP/mtp-*.gguf` beside the model).

What has been run: greedy output with scripted drafts that are wrong at different positions is token-for-token the output of plain
decoding on small random models of Gated DeltaNet + attention (the Qwen3.5 layout), RWKV 6, RWKV 7, Mamba 2 + attention (Falcon-H1),
Mamba 1 + MoE (Jamba) and Zamba2, on the processor; and with a draft model that is a Qwen3.5-layout model itself
(`rust/engine/src/spec_state_tests.rs`). A small random Qwen3.8-Flash-Next model (two residual streams, three delta layers, an n-gram
layer, an attention layer whose token indexer has more blocks than it selects, a MoE in every layer) is run the same way, in F32 and
as Q4_K_M (`rust/engine/src/spec_exact_tests.rs`). Not run: any real checkpoint, a graphics card (the device state buffers are copied
by the same call, but only the RWKV copy has a test, on the CPU backend standing in for a device), Kimi Delta Attention, DeepSeek-V4,
Inkling and MiniMax-M3.

## Exactness

* **Greedy requests** produce the tokens of plain decoding; a draft token is accepted when it is the target's argmax. How exact that
  is depends on the kernels, see [Greedy output and rounding](#greedy-output-and-rounding) below.
* **Sampled requests** (temperature, top-k, top-p, min-p, typical-p, repetition / presence / frequency penalties, logit bias,
  `allowed_token_ids`, `bad_words`, `min_tokens`) are verified with the speculative sampling rule of Leviathan et al. and Chen et al.
  (accept token `x` with probability `min(1, p(x) / q(x))`, otherwise draw from `norm(max(0, p - q))`, plus a bonus token when all
  are accepted), where `p` is the filtered target distribution of the request at that position. The emitted tokens have the
  distribution of plain sampling. A draft source without a probability (n-gram, suffix, MTP argmax) is a point mass `q`; the draft
  model draws from its own distribution filtered with the request's parameters.
  Seeded requests are reproducible (the same seed gives the same text with the same engine configuration); the text differs from the
  one without speculation because the random numbers are consumed differently.
* **Grammar-constrained requests** speculate: the grammar mask is applied to the target distribution at each position and advances with
  each accepted token.
* **Logprobs** of the emitted tokens come from the target distribution at their position, never from the draft.
* A request opts out with `"speculative": false` in its body.
* Mirostat requests, requests with `n > 1` and requests with image embeddings do not speculate.

### Greedy output and rounding

A report of a Qwen3.8-Flash-Next `IQ3_XXS` file on the CPU gave 189 tokens with `--speculative suffix` and 176 without it for the same
greedy prompt. The state copy and rollback were not the cause (see the tests below). The cause was rounding. A verification pass runs
the target on several rows at once, and the CPU kernels that are fast for several rows add the terms of a dot product in another
order than the kernels of a single-token step: the 16-row float panels (F32, F16 and BF16 weights: the router, the gates of the
hyper-connections, small tensors that stay unquantized in every file), the predecoded and eight-row panels of Q2_K, Q3_K, Q4_K, Q5_K
and Q6_K (the 4-bit to 6-bit formats of nearly every mixed quantization), the batch-one AVX2 kernel of Q4_K to Q6_K, and the
expert kernels of a batch of tokens. A last-bit difference is harmless in a float model, but the quantized kernels round their input
to 8 bits, and a last-bit difference moves some of those roundings by a whole step. On small random models the logits of a six-row
pass differed from single-token decoding by up to 1.2e-2 (Q8_0), 1.5e-2 (Q4_K_M), 1.8e-2 (Q2_K) and 4.4e-2 (Q4_K_M, Qwen3.8-Flash-Next
layout) of the largest logit, and flipped a greedy token (`NOISE` lines of `spec_exact_tests`). Where two tokens are close, the text
then differs after that token, and the length with it.

What the engine does now: the passes that verify draft tokens, and the re-run of the accepted prefix after a rejection, run with
batch-invariant CPU kernels (`cpu_kernels::BatchInvariant`). With them every row of a pass gets exactly the bits it gets as the only
row of a call: no prompt panels, each token through the batch-one kernel's float order, the experts of one token at a time. Plain
decoding is unchanged; it uses the single-token kernels already. `FLLM_SPEC_EXACT=0` switches this off (the prompt kernels are used,
the text is then equal up to rounding only), `FLLM_BATCH_INVARIANT=1` keeps the invariant kernels for every call (a request then
gives the same bits whatever else the server runs beside it, at the price of slower prompts).

The cost of exactness used to be a whole second decoding: most projections of a small model fell below the row-block threshold,
so every token streamed the weights again on its own dispatch. The exact kernels now read and unpack each block once per token
group (up to four tokens share the unpacking in registers) and run one dispatch per projection, in the batch-one kernel's float
order, so a token keeps its single-token bits while the weights are read once. This holds on AVX2 and AVX-VNNI hosts without
AVX-512 kernels (`wide` off); with AVX-512 or on NEON the pass keeps the row blocks and the token loop. The experts of a
verification pass still run one token at a time.

Measured on a 10-thread AVX2 CPU (no AVX-VNNI, no AVX-512), tiny random models of 256 channels:

| Check | Prompt kernels (before) | Batch-invariant kernels (now) |
|---|---|---|
| Logits of a 6-row pass against single-token steps, 12 models (Qwen3.5 layout F32, Q8_0, Q4_K_M, Q2_K; Qwen3.8-Flash-Next layout F32, Q4_K_M; Llama F32, Q8_0, Q4_K_M; Qwen3 Q8_0; Qwen3-MoE Q8_0; RWKV 7), 47 positions each | bit-identical only for Llama and Qwen3 Q8_0 (47/47) and nearly for Qwen3-MoE Q8_0 (46/47); the other nine models 0 to 17 of 47 | bit-identical at all 47 positions in all 12 models |
| Requests (12 per model, each alone, scripted drafts wrong at every position in turn) whose text changed | Qwen3.8-Flash-Next layout Q4_K_M 4 of 12, Llama Q4_K_M 1 of 12, Qwen3.5 Q2_K / Q4_K_M and Qwen3.8 F32 0 of 12 | 0 of 12 everywhere |
| Projection kernels, token alone against the same token in a batch of 2 to 16 rows (22 formats) | F32, F16, BF16 from 4 rows, Q3_K from 4, Q2_K from 8, Q4_K / Q5_K / Q6_K from 2 differ; Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, the lattice IQ formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S), IQ4_NL, IQ4_XS, MXFP4 and Q2_0 already agree | all agree |

Cost of a verification pass against the inexact one (one 4096-column projection of 320 MB, 4 threads, fastest of 25 runs, an
AVX-VNNI host; the shared host moves single figures by about 10 %): a 7-row pass cost about as much as seven single tokens
before (Q4_K 51 ms against 35 ms inexact, Q6_K 68 ms against 29 ms, Q4_0 82 ms against 44 ms). Now Q4_K costs 29 ms (0.85x
inexact), Q6_K 26 ms (0.96x), Q5_K similar, Q3_K 43 ms (0.92x), Q2_K 65 ms (0.94x), IQ4_XS 49 ms (0.84x), Q4_0 55 ms (1.14x),
Q5_0 42 ms (1.31x), Q8_0 28 ms (1.22x against its tile kernels; its exact panels predate this work), BF16 29 ms (2.0x against
the 16-row prompt panel) and F32 18 ms (1.8x against its prompt panel). At 2 and 4 rows the exact pass is at or below the
inexact one for the K formats; at 11 rows Q4_K still costs 1.4x inexact. The DRAM floor of the 320 MB projection at 24 GB/s
is 13 ms; the inexact pass is itself compute bound (unpacking and dots), so the exact pass cannot beat it by reading less.
Q4_K on a CPU without AVX-VNNI still pays: its batch-one kernel (`gemv_avx2`) sums in another order than the panel kernel, so
the pass runs it per token over row blocks.

An F32, F16 or BF16 verification pass runs as one dispatch over four-row panels: every token still goes through the batch-one
tile kernel, in the same order of sums, but each loaded weight vector serves up to six tokens of the call instead of one, so the
weights of a row are read once per eight columns. This needs the four-row AVX2 tile to be the single-token path, so it applies to
hosts without a 512-bit float kernel; with AVX-512 BW (or BF16 dot) the single-token call takes the wide kernel and the pass keeps
the row blocks. On an AVX-VNNI host, seven rows of the 320 MB projection: F32 34.0 -> 25.0 ms (3.86x -> 2.80x of a one-row step);
BF16 goes from the row blocks (39 ms) to 29 ms on the same tile. `batched_float_panels_give_each_token_the_single_token_bits`
compares the raw `f32` bits of every token against a single-token call, including a column count that is not a multiple of eight
and a row tail, and its three mutations (fma replaced by mul+add, another reduction lane, fma in the scalar tail) each fail it.

End to end with speculation, Qwen2.5-0.5B-Instruct converted to F32 GGUF (`fllm-rs convert --outtype f32`), CPU, 2 threads,
`--speculative suffix`, exact pass on, three alternating rounds of the old and the new binary over three prompts (plain decoding of
both binaries is identical code, and its spread of 7.8 to 10.2 tokens/s shows the host noise):

| Binary | Plain, tokens/s (median) | Speculative, tokens/s (median) | Speculative / plain |
|---|---:|---:|---:|
| before | 8.3 | 16.0 | 1.86 |
| with the F32 panels | 9.7 | 24.0 | 2.50 |

The greedy text of the two modes was equal in all 18 runs. The median ratio is the figure to quote (the absolute numbers moved with a
plain baseline that drifted by 17 % between the rounds); in the round whose plain baseline matched (9.5 to 9.8 tokens/s for both
binaries), speculative decoding went 18.3/16.9/14.5 -> 23.7/24.9/23.4 tokens/s.

End to end on Qwen2.5-0.5B Q4_K_M the edit prompt of the table above went from 67.1 to 89.8 tokens/s, with the text of plain decoding.
A pass over five rows took 71 ms before and 39 ms now (inexact 34 ms).

What this does not prove:

* Bit equality was checked on the AVX2 and the AVX-VNNI tier (22 formats, random shapes, 1 to 16 rows, 1 to 8 threads, activations at
  the edges of their range). The AVX-512 (also the `avx512` build feature with its AMX and 16-row prompt GEMMs) and NEON kernels keep the
  token loop; `an_exact_pass_equals_plain_decoding_for_any_shape_thread_count_and_activation` runs on whatever CPU runs the test suite
  and fails if a kernel breaks the rule there.
* Graphics-card backends (CUDA, HIP, Vulkan, Metal) keep their own verification kernels. Rounding differences between a one-row and
  a multi-row pass on a device are not removed, so on a device the text can differ from plain decoding on a near-tie.
* The only real checkpoint in this check is Qwen2.5-0.5B (Q4_K_M and F32), not the 76 GB `IQ3_XXS` file of the report. Attention over long contexts (the tests use
  at most 64 positions) and grammar-constrained requests are not covered by a bit-equality test.
* A request that shares the server with others is only equal to its solo run when `FLLM_BATCH_INVARIANT=1` is set: plain
  decoding of several sequences in one pass uses the multi-row kernels too.

The tests are `rust/engine/src/spec_exact_tests.rs` (kernels, 6-row noise, scripted speculation on Qwen3.5, Qwen3.8-Flash-Next, Llama and
Qwen3-MoE layouts in F32, Q8_0, Q4_K_M and Q2_K) and `rust/engine/src/spec_state_tests.rs` (state rollback).

## Metrics

`/metrics` exports `fllm_spec_steps_total`, `fllm_spec_proposed_tokens_total`, `fllm_spec_accepted_tokens_total`,
`fllm_spec_acceptance_ratio`, `fllm_spec_mean_accepted_length`, `fllm_spec_mean_tokens_per_step` and `fllm_spec_speedup_estimate`
(tokens per verification step divided by the relative cost of the step; the extra rows of a verification step are charged at 3 %
per draft token and the draft work is measured, so the estimate is rough: use the measurement below).

## When it helps

Decoding is memory bound: a verification step that checks 5 draft tokens costs little more than a step for one token, so every
accepted token is nearly free. The gain is the mean number of tokens per step divided by the extra cost.

* `ngram` and `suffix` cost nothing when they find no match and shine on code editing, summarization, extraction, RAG with quoted
  context and agent loops that repeat tool output. They gain little on free-form chat.
* `draft` helps on every kind of text when the draft model agrees with the target often (same family, 1/10 of the size, for example a
  0.5B-1B model for an 8B-14B target). It costs the draft's memory and a draft step per token: with a draft that is slower than 10 %
  of the target it can lose. Check `fllm_spec_acceptance_ratio` and the measurement below.
* Large batches (many concurrent sequences) already use the GPU well; speculation helps most with 1 to 8 sequences.

## Measuring the speedup (Colab recipe)

Use an 8B model on a T4, L4 or the RTX PRO 6000 Blackwell of a G4 instance, for example a Q4_K_M Llama-3.1-8B-Instruct and a
Llama-3.2-1B-Instruct draft of the same tokenizer (a `llama-3.1-8b` 128k vocabulary and the 1B model share it).

```
# plain
fllm-rs serve --model <8B>.gguf --device cuda --port 8000 &
fllm-rs bench --url http://127.0.0.1:8000 --model <id> --repeats 3      # tokens/s without speculation
# per method (restart the server each time)
fllm-rs serve --model <8B>.gguf --device cuda --speculative ngram --num-speculative-tokens 5 --port 8000
fllm-rs serve --model <8B>.gguf --device cuda --speculative suffix --port 8000
fllm-rs serve --model <8B>.gguf --device cuda --speculative draft --speculative-model <1B>.gguf --num-speculative-tokens 5 --port 8000
fllm-rs bench --url http://127.0.0.1:8000 --model <id> --repeats 3
curl -s localhost:8000/metrics | grep fllm_spec_      # acceptance ratio, mean tokens per step
```

Run each with a repetitive workload (a code-editing or summarization prompt) and with an open chat prompt, once greedy
(`temperature 0`) and once sampled (`temperature 0.7`), and compare tokens/s against the plain run. The acceptance ratio and
`fllm_spec_mean_tokens_per_step` explain the result. The numbers depend on the workload; none are claimed here.

## Device sampling

`FLLM_DEVICE_SAMPLING` (on by default when the model runs on CUDA, `0` keeps the host sampler, `1` asks for it on any backend) runs the sampler of decode steps on the CUDA device instead of copying the logits of every sampled row to the
host: logit bias, repetition / presence / frequency penalties, the `min_tokens`, `allowed_token_ids` and `bad_words` controls,
temperature, top-k, min-p, typical-p, top-p, a seeded draw and the log-probabilities (see `cuda/sampling.cu`). The draw is a
Gumbel-max over the surviving tokens with Philox-4x32-10 noise keyed by the request seed, the draw number and the token id, so it
depends on nothing but `(seed, draw number, logits)`. The host sampler uses the same generator for its uniform numbers
(`FLLM_SAMPLER_RNG=xorshift` restores the old generator). The device and the host sampler are separate implementations: they select
the same *distribution* (tested statistically), and `sampling::device_sample_reference` is the host function that reproduces the
device's choice token for token. Ties at a top-k, top-p or typical-p threshold are kept on the device. Grammar-constrained rows send
the mask as a bitmask; DRY and Mirostat rows keep sampling on the host. Default: on for CUDA since the device kernels ran on an A100 (`fllm-rs selftest-gpu --only sampling`: 16 checks ok; Qwen2.5-7B bf16, 16 users with
`temperature 0.7`, `top_p 0.95`: 336 -> 786 tokens/s; seeded repeats equal, other seeds differ, log-probabilities sorted, a JSON schema and a stop
sequence honoured, frequency penalty as on the host). Not measured: other cards, ROCm.

## Scheduling

| Flag | Default | Meaning |
|---|---|---|
| `--scheduling-policy fcfs\|priority` | `fcfs` | `priority` serves the smaller `priority` value of the request first; a waiting request of better priority preempts the worst running sequence when all slots are taken or the KV pool is full (the preempted sequence is recomputed) |
| `--max-seqs N\|auto` | 16 | `auto`: on a GPU as many sequences as the KV pool holds at 512 tokens each, at most 256 (on the CPU 16) |
| `--kv-watermark-blocks N` | 1 % of the pool (at most 64) | a waiting sequence is admitted only if this many blocks stay free for the running ones |
| `--max-num-partial-prefills N` | 0 (no limit) | at most N sequences prefill in one step |
| `--long-prefill-token-threshold T`, `--max-long-partial-prefills N` | 0, 1 | prompts longer than T count as long; at most N of them prefill per step, shorter prompts interleave |
| `--chunked-prefill-policy prefill-first|decode-first` | `decode-first` | `decode-first` keeps one token of each step's budget per running decoder out of the prompt chunks' reach: a user whose prompt is done gets the answer streamed while the prompts of others are still read (4 users with 2000-token prompts on Vulkan: first tokens after 9 to 32 s instead of all after 31 s); `prefill-first` reads every waiting prompt first |\|decode-first` | `prefill-first` | `decode-first` keeps one token of each step's budget per running decoder out of the prompt chunks' reach (lower inter-token latency under load) |
| `--multi-step N` (alias `--num-scheduler-steps`) | 1 (off) | up to N decode rounds per scheduler round while the batch is unchanged: no new request waits, nothing finished, no prompt is being read. It saves the scheduler's bookkeeping between rounds, not forward passes (the forward passes stay the same number), at the price that new requests and cancellations are noticed up to N rounds later and a stop string is noticed by the server after the extra tokens exist (they are discarded, never sent). Speculative decoding, grammar-constrained requests, media and beam search always run single steps. Accepted on the CPU backend only; on an accelerator it is ignored with a message because it has not been verified there (`FLLM_MULTI_STEP_UNVERIFIED=1` overrides) |
| `--preemption-mode recompute\|swap`, `--swap-space GiB` | `recompute`, 0 | `swap` copies the KV blocks of a preempted sequence to host memory and back instead of recomputing the sequence; it needs KV block operations on the backend (checked at start-up) |

`n > 1` and `best_of` (the `n` candidates with the highest cumulative log-probability of `best_of` samples; not with `stream`) fork the sequence after the
prompt by copying the tail KV block; on an accelerator the block copy is verified on the device at start-up.

Request fields: `priority` (integer, smaller first), `timeout` (seconds; the request is aborted with an error when it has not finished by
then, queue time included). `/metrics`: `fllm_queue_wait_seconds`, `fllm_preemptions_total`, `fllm_request_timeouts_total`, and the
existing running/waiting gauges. `FLLM_CUDA_GRAPH_MAX_ROWS` (default 64, at most 256) raises the largest batch the CUDA graphs
cover.

See [changes/spec.md](changes/spec.md) for the full list.

## Parallel block speculation (DSpine and DFlash)

`--speculative dspine` and `--speculative dflash` (auto-selected when passing `--speculative-model` pointing to a `DSpineDraftModel`, `DFlashDraftModel`, or `DFlash2DraftModel` checkpoint such as `tencent/Qwen3.8-27B-DSpine-b16` or `tencent/Qwen3-8B-DSpine-b16`, including Hugging Face repositories without `tokenizer.json`) run block-parallel speculative drafting:

- Multi-layer target hidden states (`target_layer_ids`) are tapped from committed prefill, decode, and accepted verification rows (never from rejected rows), projected via `fc` + `hidden_norm`, and appended to each draft layer's sliding-window context KV cache.
- DSpine runs causal block attention + per-layer `DSpineCodeBridge` adjacent-position gating and serial `RefinementTail` verification (both greedy decomposed scoring and sampled table distributions with exact speculative verification).
- DFlash runs block-parallel decoding without a bridge or refinement tail and verifies against the target's LM head.
- Both support stateful hybrid targets (such as Qwen3.5 / Qwen3.8 GatedDeltaNet + Attention) cleanly alongside pure attention targets.

## Image models

A diffusion model has no tokens to verify, so there is no exact speculation: a skipped or predicted step changes the picture. The counterpart is
the step cache (`step_cache` of `/v1/images/generations`, off by default): the first block of the step is the check, and the remaining blocks run
only when it differs too much from the last computed step. See [server-api.md](server-api.md#step-cache).

## Not implemented

Tree verification of drafts (`speculative::verify_tree` is implemented and tested, while the decoder runs linear chains rather than tree attention masks), `n > 1` for models with recurrent layers, the stateful prefix cache, prompt log-probabilities / `echo` log-probabilities, and host-memory prefix-cache tiers. (Note: EAGLE, EAGLE-3, Medusa heads, and DSpine/DFlash chain speculation are wired via `--speculative` + `--speculative-model`.)

