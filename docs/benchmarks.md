# Benchmarks against other engines (2026-10-29)

Two Linux laptops, one night, the same client for every engine. Read the limits at the end before quoting a number.

## Method

`scripts/bench_compare.py` starts each engine once, loads the same model file, warms it up and sends it three requests of its own:

* a text of about 380 random words (546 tokens, a different one per request, so no prompt cache can help) followed by "continue the story",
* 128 new tokens, temperature 0, `ignore_eos`, streamed through `/v1/completions` of the OpenAI interface, which all of them speak;
* **prompt speed** = prompt tokens / time to the first token (it includes producing the first token), **decode speed** = (new tokens - 1) / (last token - first token).
  Both are medians of the three requests.

GGUF engines get the same `.gguf` file (Q4_K_M from bartowski): llama.cpp `llama-server`, Ollama (the file imported with a Modelfile), fLLM. For
vLLM and SGLang, which do not run Q4_K_M, all three engines get the same 4-bit AWQ checkpoint (AMead10/Llama-3.2-3B-Instruct-AWQ). FastFlowLM, the
engine of the AMD NPU, runs its own NPU-specific model files (`llama3.2:3b`, `llama3.1:8b`): same model family, **not the same weights**. Context
4096 everywhere, one request at a time.

## Machines

| | NVIDIA laptop | AMD laptop |
|---|---|---|
| Model | Dell Precision 7680 | Dell Pro 5 14 |
| CPU | i7-13850HX (AVX2, no AVX-512), 30 GB | Ryzen AI 5 PRO 435 (Zen 5, AVX-512), 14 GB |
| GPU | RTX 2000 Ada Laptop, 8 GB, sm_89 | Radeon 840M (4 CUs, RDNA 3.5, `gfx1153`), memory shared with the system |
| Driver | NVIDIA 595.99.02 | Mesa 26.0.8 (RADV), ROCm 7.1 (Ubuntu packages) |
| NPU | none | AMD XDNA 2 (`aie2p`, 8 columns, firmware 1.1.2.64) |
| OS | Ubuntu 26.04, kernel 7.0 | the same |

Versions: fLLM `001a96b` (CUDA test build) and `79d550e` (Vulkan, HIP), llama.cpp b11988 (release binaries: CPU, Vulkan, CUDA 12.8, ROCm),
Ollama 0.40.13, vLLM 0.32.0, SGLang 0.5.22, FastFlowLM 1.0.11.

## NVIDIA RTX 2000 Ada laptop (8 GB)

Llama-3.2-3B / Llama-3.1-8B Q4_K_M. Prompt tok/s / decode tok/s.

| Engine, backend | 3B | 8B |
|---|---|---|
| **fLLM, CUDA** | **3838** / 92.5 | 1481 / **44.6** |
| llama.cpp, CUDA | 3353 / **93.5** | 1591 / 42.9 |
| Ollama, CUDA | 3644 / 92.5 | **1733** / 42.8 |
| llama.cpp, Vulkan | 2694 / 83.2 | 1275 / 39.1 |
| fLLM, Vulkan (native) | 1569 / 54.5 | 631 / 31.6 |
| **fLLM, CPU** | **267** / **32.8** | **120** / **15.6** |
| llama.cpp, CPU | 169 / 25.5 | 71 / 11.8 |

Llama-3.2-3B, the same 4-bit AWQ checkpoint:

| Engine | Prompt tok/s | Decode tok/s |
|---|---|---|
| **fLLM, CUDA** | **5244** | **99.5** |
| SGLang | 4904 | 95.2 |
| vLLM | 4792 | 93.0 |

Reading: on CUDA the decode speeds are within a few percent of each other (the memory bandwidth of the card is the limit), fLLM is ahead on the 3B
prompt, and Ollama and llama.cpp are ahead on the 8B prompt. fLLM's CPU kernels are 30 to 70 % faster than llama.cpp's on this machine. The
Vulkan backend is the weak spot: 35 % behind llama.cpp's Vulkan decode on this card (cause not found; the work-group size of the matrix-vector
shader was swept and is not it).

### Prompt length and simultaneous requests (2026-10-30)

The same client (`scripts/bench_compare.py --prompt-words 60,380,1500 --concurrency 1,4,8`, tables by `scripts/bench_table.py`), every request a new
random text, 128 new tokens, medians of three runs (one burst per cell for 4 and 8 requests), context sized for the longest prompt, `OLLAMA_NUM_PARALLEL` /
`--parallel` = the largest burst. "(1)" = one request alone: prompt tok/s, decode tok/s, time to the first token (TTFT). "(4)" and "(8)" = that many requests
sent at the same moment: **aggregate** generated tokens per second (all tokens / time until the last request ended) and the **median** TTFT.
Llama-3.1-8B was measured with 1 and 4 requests only (8 GB card). The prompts are ~130, ~580 and ~2100 tokens (the tokenizers differ by a few percent).
Versions: llama.cpp b11988, Ollama 0.40.13, vLLM 0.32.0, SGLang 0.5.22. fLLM = this tree: the CUDA binary was built on the laptop (sm_89 only, FlashInfer
prompt attention, CUDA 12.4); the "before" rows are the `colab-latest` CUDA build of commit `ea04c42` (sm_75/80/89/120), fLLM Vulkan is the native
backend (`vulkan:1`) of the same tree. The GPU was otherwise idle, one engine at a time; expect a few percent of noise between sessions (the "before"
and "now" CUDA rows for the same code differ by up to 4 %).


#### Llama-3.2-3B-Instruct-Q4_K_M


~60 words (~130 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 2663.0 | 97.2 | 0.04 | 269.9 | 0.21 | 399.6 | 0.38 |
| fLLM CUDA, before (0.1.12 build) | 2638.9 | 96.9 | 0.04 | 266.9 | 0.21 | 396.1 | 0.38 |
| **fLLM Vulkan** | 1813.8 | 76.5 | 0.06 | 142.0 | 0.23 | 182.2 | 0.38 |
| llama.cpp CUDA | 2272.3 | 94.6 | 0.05 | 154.1 | 0.19 | 315.3 | 0.35 |
| llama.cpp Vulkan | 1550.0 | 82.8 | 0.07 | 109.9 | 0.6 | 108.0 | 2.68 |
| Ollama | 2704.1 | 93.8 | 0.05 | 82.7 | 4.19 | 127.8 | 4.93 |

~380 words (~581 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 4289.0 | 91.3 | 0.13 | 221.1 | 0.46 | 293.2 | 0.73 |
| fLLM CUDA, before (0.1.12 build) | 4209.9 | 91.0 | 0.13 | 212.3 | 0.52 | 275.2 | 0.86 |
| **fLLM Vulkan** | 2660.0 | 74.5 | 0.21 | 108.0 | 0.83 | 133.2 | 1.29 |
| llama.cpp CUDA | 3323.9 | 91.5 | 0.16 | 191.8 | 0.55 | 227.4 | 1.21 |
| llama.cpp Vulkan | 2733.1 | 80.4 | 0.2 | 128.5 | 0.68 | 120.6 | 2.25 |
| Ollama | 3875.6 | 91.1 | 0.15 | 198.5 | 0.4 | 227.9 | 0.84 |

~1500 words (~2117 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 4903.5 | 89.5 | 0.42 | 131.0 | 1.32 | 155.3 | 2.18 |
| fLLM CUDA, before (0.1.12 build) | 4822.1 | 89.3 | 0.43 | 102.8 | 1.94 | 111.0 | 3.59 |
| **fLLM Vulkan** | 2816.0 | 68.3 | 0.74 | 64.0 | 2.2 | 74.0 | 4.67 |
| llama.cpp CUDA | 3383.8 | 85.5 | 0.61 | 109.2 | 1.94 | 115.7 | 3.41 |
| llama.cpp Vulkan | 2948.7 | 75.3 | 0.7 | 82.7 | 2.21 | 82.5 | 3.88 |
| Ollama | 4166.5 | 85.2 | 0.51 | 117.8 | 1.35 | 126.4 | 2.66 |

#### Meta-Llama-3.1-8B-Instruct-Q4_K_M


~60 words (~140 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 1145.5 | 46.3 | 0.09 | 134.5 | 0.51 | - | - |
| fLLM CUDA, before (0.1.12 build) | 1136.2 | 46.3 | 0.09 | 134.1 | 0.52 | - | - |
| **fLLM Vulkan** | 698.4 | 39.3 | 0.15 | 68.0 | 0.59 | - | - |
| llama.cpp CUDA | 1312.0 | 43.5 | 0.08 | 121.1 | 0.34 | - | - |
| llama.cpp Vulkan | 789.6 | 38.9 | 0.14 | 71.6 | 1.35 | - | - |
| Ollama | 1659.8 | 43.4 | 0.09 | 118.3 | 0.38 | - | - |

~380 words (~599 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 1689.7 | 44.4 | 0.32 | 106.8 | 1.16 | - | - |
| fLLM CUDA, before (0.1.12 build) | 1688.1 | 44.4 | 0.32 | 105.0 | 1.22 | - | - |
| **fLLM Vulkan** | 996.2 | 41.5 | 0.55 | 54.3 | 2.21 | - | - |
| llama.cpp CUDA | 1594.5 | 42.7 | 0.34 | 94.7 | 1.22 | - | - |
| llama.cpp Vulkan | 1252.8 | 38.3 | 0.44 | 67.3 | 1.8 | - | - |
| Ollama | 1887.0 | 42.6 | 0.31 | 96.2 | 0.89 | - | - |

~1500 words (~2158 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 1974.3 | 44.0 | 1.05 | 52.8 | 4.06 | - | - |
| fLLM CUDA, before (0.1.12 build) | 1969.7 | 44.0 | 1.05 | 45.5 | 4.88 | - | - |
| **fLLM Vulkan** | 1094.4 | 33.2 | 1.89 | 29.7 | 7.13 | - | - |
| llama.cpp CUDA | 1598.1 | 41.1 | 1.3 | 54.3 | 4.25 | - | - |
| llama.cpp Vulkan | 1352.0 | 37.1 | 1.53 | 42.4 | 5.0 | - | - |
| Ollama | 2038.1 | 41.0 | 1.04 | 60.3 | 2.84 | - | - |

#### Llama-3.2-3B, the same 4-bit AWQ checkpoint for all engines


~60 words (~96 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 4215.9 | 104.5 | 0.03 | 329.1 | 0.1 | 522.9 | 0.18 |
| fLLM CUDA, before (0.1.12 build) | 4176.6 | 104.4 | 0.03 | 328.7 | 0.1 | 516.4 | 0.18 |
| vLLM | 2988.8 | 94.7 | 0.04 | 339.9 | 0.1 | 631.7 | 0.18 |
| SGLang | 3527.2 | 96.8 | 0.03 | 223.3 | 0.92 | 645.7 | 0.12 |

~380 words (~547 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 6182.1 | 97.5 | 0.09 | 267.4 | 0.35 | 369.1 | 0.57 |
| fLLM CUDA, before (0.1.12 build) | 5805.8 | 97.3 | 0.09 | 254.8 | 0.41 | 343.9 | 0.69 |
| vLLM | 5366.8 | 92.2 | 0.1 | 269.0 | 0.39 | 412.6 | 0.51 |
| SGLang | 5491.3 | 94.7 | 0.1 | 275.2 | 0.39 | 430.5 | 0.68 |

~1500 words (~2083 prompt tokens)

| engine | prompt tok/s (1) | decode tok/s (1) | TTFT s (1) | agg tok/s (4) | TTFT s (4) | agg tok/s (8) | TTFT s (8) |
|---|---|---|---|---|---|---|---|
| **fLLM CUDA** | 6449.6 | 95.1 | 0.32 | 158.5 | 1.01 | 189.7 | 1.68 |
| fLLM CUDA, before (0.1.12 build) | 6375.6 | 94.8 | 0.32 | 118.9 | 1.64 | 123.4 | 3.18 |
| vLLM | 6222.6 | 86.4 | 0.33 | 158.7 | 0.97 | 198.1 | 1.69 |
| SGLang | 5381.1 | 87.9 | 0.39 | 151.8 | 0.99 | 194.6 | 1.87 |

#### Reading the numbers

* **CUDA, one request.** Decode speeds are within 3 to 4 % of each other on every model (the memory bandwidth of the card is the limit). The prompt of
  fLLM is the fastest for the 3B model at every length (4289 / 4904 against 3876 / 4167 tok/s for Ollama at 580 / 2100 tokens) and, on the 4-bit AWQ
  checkpoint, ahead of vLLM and SGLang too. On Llama-3.1-8B it is **10 % behind Ollama at 600 tokens (1690 against 1887) and 3 % at 2100 tokens** (in tokens each engine reports: Ollama counts 34 more tokens for the same text because it adds its chat template; with identical token ids fLLM is 7 to 9 %
  behind llama.cpp and Ollama, see the third pass below). An int8 tensor-core GEMM for Q4_K that exists in the tree (`cuda/qmma4k.cu`, never built or called) was wired in for a test: after one
  fix (it ignored the fused gate/up activation) it wrote the right text but was slower than the FP16 kernel on this card (1736 against 2017 tok/s on the
  8B prompt). It stays unused; the gap is the Q4_K prompt GEMM.
* **CUDA, simultaneous requests.** The aggregate rises with 4 and 8 requests (3B, short prompts: 97 -> 270 -> 400 tok/s; Ollama 94 -> 83 -> 128) and is the
  best of the GGUF engines everywhere, **Llama-3.1-8B with four 2100-token prompts included (55 to 57 against 51 to 52 for Ollama and 53 for llama.cpp when the
  three run one after the other on a quiet GPU, third pass below; the second pass had measured 54 against 61 for Ollama, which was not seen again)**. On the AWQ checkpoint fLLM equals vLLM and SGLang with 4 requests, is 10 % behind at 8
  requests with a medium prompt (369 against 413 / 431) and 17 % behind with short prompts (523 against 632 / 646). Profiled: the weight kernels there already
  stream at the card's bandwidth; what remained was the decode attention kernel (about 100 us per layer for 8 sequences), fixed in the second pass below (8 short requests: 530 -> 655 tok/s, vLLM 632).
* **No batching collapse on this card**, neither with CUDA nor with Vulkan: the aggregate grows with the number of requests in every row of the tables
  (Vulkan 3B: 76 -> 142 -> 182 tok/s). The collapse reported for a Radeon 840M (28 -> 10 tok/s with 8 requests) does not occur here.
* **Vulkan on the NVIDIA card** (numbers of the first session; the third pass below raised the 8B prompt speed by 25 %) is within 3 to 5 % of llama.cpp's
  Vulkan prompt on the 3B model (2660 / 2816 against 2733 / 2949 tok/s) and about 20 % behind on the 8B model (996 / 1094 against 1253 / 1352). Decode: 8 % behind on the 3B model (76.5 against 82.8), ahead on the 8B model (41.5 against 38.3).
  With several requests fLLM's Vulkan aggregates more than llama.cpp's for short prompts (182 against 108 with 8 requests), about the same for medium ones,
  and less for 2100-token prompts (74 against 82). CUDA is 1.3 (decode) to 1.7 (prompt) times faster than Vulkan on the same card.
* **What changed for these numbers** (see the changelog): (1) CUDA: a batch that held one prompt chunk and the decode rows of other requests sent the
  **whole** batch, prompt rows included, to the per-row decode attention kernel (36 % of the GPU time); the prompt rows now keep the tensor-core kernel
  (3B, four 2100-token requests: 103 -> 131 tok/s aggregate, TTFT 1.9 -> 1.3 s; 8 requests: 111 -> 155 tok/s). (2) Vulkan: the prompt attention runs on
  cooperative matrices (4.9 ms -> 0.8 ms per layer and 512 rows at 2000 tokens of context) and the matrix product uses a 128 x 64 tile with a 64-wide K
  step, a prefetch of the next step and binary16 activations (about 1.3 times faster than the 64 x 64 tile). Llama-3.2-3B, prompt of 2100 tokens:
  1431 -> 2816 tok/s; decode at that context 55 -> 68 tok/s.
* **Still open** (see the second pass below for what was found since): the CUDA Q4_K prompt GEMM (8B) and with it the aggregate of several long 8B prompts; the Vulkan matrix product reaches
  roughly 14 TFLOPS (llama.cpp's about 20): an experiment without the weight fetch was 1.8 times faster, so the packed-weight fetch and decode in front of the
  tensor cores bound it, not the tensor cores; Vulkan decode of `Q6_K` (the output projection) streams at about 155 GB/s against 230 GB/s for the Q4_K kernels.

### Second CUDA pass (2026-10-30, same RTX 2000 Ada laptop)

Profiled with `nsys` (`ncu` is not available without root: the driver restricts the GPU performance counters), then changed. Same client and method as above
(`scripts/bench_compare.py`, medians of three runs, 128 new tokens, every request a new text); "before" = the CUDA binary of the previous section, "now" = this
tree, both built on the laptop (sm_89, FlashInfer headers, CUDA 12.4) and measured in the same session, vLLM 0.32.0 in the same session too. **The laptop is shared
with other test jobs; no other job used the GPU during these runs as far as `nvidia-smi` and `ps` showed, but a few percent of noise between runs of one
session is normal** (the 3B AWQ one-request prompt row moved from 4441 to 4174 tok/s between "before" and "now" on a 25 ms time to first token).

**What the profile showed.** (1) The decode attention kernel took about 91 us per layer for eight sequences of 200 tokens. A CUDA graph is recorded for the longest
context of the pool (32768 tokens for the 3B model), and the kernel sized its grid and its merge kernel for that: 64 splits for every row and head, 4096 blocks
of which 63 in 64 had no key to read, plus a merge over 64 partial results. The rows now use the splits their own length needs and the other blocks return
at once (about 1024 blocks at most, a row of one split writes its result directly): **Llama-3.2-3B AWQ, 8 simultaneous short requests: 530 -> 655 tok/s
(vLLM 632 in the same session)**. (2) The weight kernels of both models stream at the card's bandwidth (mmvq / Marlin, in the 8B run 22.7 ms of a 28 ms decode
step for 4 sequences read 5 GB of weights once), the GPU is 97 to 99 % busy in every burst of the 8B runs (no host gaps, sampling runs on the device), and
CUDA graphs were already on for batched decode steps; nothing is left to win from launch or scheduler overhead there.

Llama-3.2-3B-Instruct, the 4-bit AWQ checkpoint (aggregate tokens/s of 1, 4 and 8 simultaneous requests; decode tok/s of one request in brackets):

| prompt | engine | 1 request | 4 requests | 8 requests |
|---|---|---|---|---|
| ~60 words (~100 tokens) | fLLM before | (106.0) | 335.0 | 530.4 |
| | **fLLM now** | (109.4) | **374.7** | **655.3** |
| | vLLM | (94.9) | 341.9 | 632.2 |
| ~380 words (~546 tokens) | fLLM before | (99.0) | 268.9 | 376.1 |
| | **fLLM now** | (107.1) | **286.2** | **425.2** |
| | vLLM | (92.5) | 270.2 | 421.1 |

(SGLang was not run again; its row in the table above, 646 tok/s for 8 short requests, was measured in a different session.)

Llama-3.2-3B-Instruct Q4_K_M (GGUF, same session, ran after the AWQ runs; the GPU showed 13 % utilisation from another job once before the run started):

| prompt | build | decode tok/s (1) | agg tok/s (4) | agg tok/s (8) |
|---|---|---|---|---|
| ~60 words | before | 96.6 | 264.7 | 393.3 |
| | **now** | **100.9** | **293.3** | **450.4** |
| ~380 words | before | 90.3 | 216.1 | 281.3 |
| | **now** | **98.9** | **231.7** | **314.9** |


**Llama-3.1-8B Q4_K_M, the two open rows.** Measured against Ollama in one session (the previous section's numbers came from another one, and both engines were slower in this one: Ollama's time to the first token at 600 tokens was 0.31 s there, 0.36 s here):

| prompt | engine | prompt tokens counted | prompt tok/s | TTFT s | decode tok/s (1) | agg tok/s (4) | TTFT s (4) |
|---|---|---|---|---|---|---|---|
| ~380 words | fLLM before | 546 | 1471 | 0.37 | 44.5 | 101.4 | 1.44 |
| | **fLLM now** | 546 | 1500 | 0.36 | 46.8 | 104.7 | 1.41 |
| | Ollama | 580 | 1583 | 0.36 | 43.0 | 94.5 | 1.09 |
| ~1500 words | fLLM before | 2092 | 1998 | 1.04 | 44.0 | 53.8 | 3.98 |
| | **fLLM now** | 2092 | 2027 | 1.03 | 44.9 | 54.2 | 3.96 |
| | Ollama | 2126 | 2023 | 1.05 | 41.2 | 60.6 | 2.81 |

* **The "10 % behind Ollama at 600 tokens" was mostly a counting difference.** The same text is 544 tokens for llama.cpp's tokenizer and for fLLM's (checked on five of
  the benchmark prompts: identical counts), but Ollama reports 580 (and 2126 for the 2092-token prompt: 34 more at both lengths, presumably a template wrapper it adds; not examined) and the table divides that count by the time. The
  **time to the first token for the same text is within 3 %**: 0.36 s for both here (0.32 against 0.31 s in the previous session). Counted per token Ollama is 5 % faster
  at 600 tokens (1583 against 1500 for tokens it really processes: 580 against 546) and equal at 2100 tokens (2023 against 2027). The change in this pass did not
  touch the Q4_K prompt GEMM, so this stays the one place where a better kernel (int8 tensor cores: `cuda/qmma4k.cu` exists and was slower on this card when it was tried) would pay.
* **Four simultaneous 2100-token prompts: 54.2 against 60.6 tok/s (Ollama)** remains. `nsys` of that run: GPU 97 to 99 % busy; the decode phase of the four
  sequences takes 27.9 ms per step (bandwidth bound: 5 GB of weights plus 1.1 GB of key/value cache in 224 GB/s is 27 ms), the prompt phase 5.6 s for
  8400 tokens (1500 tok/s; one request alone reaches 2027, so 25 % slower per token in this phase: a prompt step of 512 rows takes 330 ms next to other
  sequences, about 250 ms alone, the GEMM kernels themselves run longer, the laptop GPU at its 60 W limit is the suspect and could not be separated from the
  other causes without hardware counters). Ollama's lead there is the prompt phase, not the scheduler or the launches.
* **Only the attention fix changed the 8B numbers, by 1 to 4 %** (decode of 4 sequences: 35.8 -> 37.0 tok/s each at 600 tokens): at 4 rows its 32 blocks of
  one or three splits were not the problem.

### Third pass (2026-10-31, same RTX 2000 Ada laptop)

Four 2100-token prompts, timings of identical token ids, the Vulkan prompt matrix product.

Llama-3.1-8B Q4_K_M. Bursts as before (four requests of ~2100 tokens at the same moment, 128 new tokens, every prompt new, medians of three bursts), and the
time to the first token of one prompt given as **token ids** (`/v1/completions` with an array for fLLM and llama.cpp, `/api/generate` with `raw` for Ollama,
which does not take ids). Every run waited until no other process computed on the GPU or held GPU memory. Two things the earlier sessions did not control
matter: (1) **the temperature**: the same fLLM binary reached 56.7 tok/s with the GPU at 45 degrees C at the start and 52.6 tok/s at 66 to 72 degrees C (the card
runs at its power limit, below), so only engines run one after the other in the same state are compared; (2) **free memory**: another process holding 150 to
200 MiB makes the KV pool fall from 9488 to 7648 tokens, below the ~8900 that four prompts of 2100 tokens plus 128 new tokens need, and the aggregate drops to
42 tok/s because the last prompt waits for a finished sequence.

**The gap to Ollama is not reproducible.** Aggregate tok/s (three bursts per run, the engines one after the other, then again; GPU 45 to 57 degrees C at the
start) and the TTFT of the four requests:

| engine | run 1 | run 2 | TTFT of the four requests (s) |
|---|---|---|---|
| **fLLM CUDA** | **56.7** | **54.6** | 1.6 / 3.2 / 4.5 / 5.5 |
| Ollama | 51.1 | 51.6 | 1.9 / 3.2 / 4.5 / 5.6 |
| llama.cpp CUDA | 53.3 | 53.0 | 2.8 / 3.9 / 5.1 / 5.3 |

Ollama stayed between 51 and 54.4 tok/s in all its bursts of this pass; the 60.6 tok/s and the 2.8 s median TTFT of the second pass were not seen again. The four
TTFTs of fLLM and Ollama have the same shape: the prompts are processed one after the other, a prompt of 2100 tokens takes 1.2 to 1.6 s.

**The card is at its power limit with every engine.** `nvidia-smi -q -d PERFORMANCE`: power limit 60 W (the maximum is 97 W, setting it needs root), "SW Power
Cap" active. `nvidia-smi dmon` during the bursts: fLLM 59 to 60 W in both phases, SM clock 1700 to 1740 MHz in the prompt phase and 1480 to 1600 MHz in the
decode phase (memory unit 99 % busy at 7801 MHz); Ollama 59 to 60 W, about 1700 and 1500 MHz. A cuBLAS float16 matrix product (PyTorch, `512 x 4096 x 14336`)
reaches 32 TFLOPS at 1410 MHz and 60 W. The throughput of every engine is set by the energy it needs per token, not by a clock it could reach.

**Scheduler** (fLLM, 4 x 2100 tokens, cool card): prompt chunk of 256 / 512 (default) tokens 55.3 / 55.6 tok/s, `--chunked-prefill-policy prefill-first` 55.7 (the
four prompts then finish together, TTFT 5.3 s each) - no difference in the aggregate, because the GPU is busy all the time and the prompt phase (8400 tokens) plus the
decode phase (128 steps) cost the same in any order. Explicit `--max-batched-tokens 1024` / `2048` give 32.8 / 18.8 tok/s: the memory plan then no longer keeps every
layer on the device and streams feed-forward weights over PCIe (`nsys`: 2.7 GB of host-to-device copies per 2121-token prompt; one prompt takes 1.58 / 1.74 s
against 1.39 s); the automatic choice (512 here) refuses such sizes. 1.8 GB of the 8 GB stay unused at the default `--gpu-memory-utilization 0.90` (6350 of 8188 MiB in
use during a burst); with 0.97 the pool holds 13792 instead of 9488 tokens and the burst gave 56.5 tok/s on a cool card. A larger pool is what protects this load
against a second process on the card.

**Kernel level** (`nsys` of one burst; `ncu` still needs root): in the prompt phase (5.8 s) the GPU is 98.8 % busy, in the decode phase (3.6 s) 97.3 %; the idle
gaps between kernels add up to 51 ms and 96 ms (2.7 % of the decode phase). 83 % of the prompt phase are the Q4_K / Q6_K GEMMs: `qgemm4k` for 14336 weight rows x
4096 columns and 512 tokens takes 2.35 ms = 25.6 TFLOPS, the cuBLAS float16 product of the same size 1.86 ms = 32.3 TFLOPS (79 %); the down projection takes
2.50 ms (24 TFLOPS). The rest of the prompt phase: activation conversion 3.4 %, FlashInfer attention 3.1 %, split-K reduction 1.6 %. The decode phase streams
6.1 GB (5 GB of weights, 1.1 GB of KV cache) in 27.9 ms = 98 % of the card's 224 GB/s. `QG_VARIANT=4` (fewer shared-memory reads per mma, built for this test)
changed the kernel times by -1 to -6 % (2325 against 2346 us, 753 against 806 us, 2400 against 2495 us), within the 4 % by which the unchanged Q6_K kernel differed
between the two profiles; the bursts gave 53.6 / 52.8 against 52.6 / 52.7 tok/s. It is not made the default.

**One prompt, the same token ids** (561 and 2121 tokens, medians of five requests):

| engine | 561 tokens: TTFT s (tok/s) | 2121 tokens: TTFT s (tok/s) |
|---|---|---|
| fLLM CUDA | 0.381 (1472) | 1.427 (1486) |
| llama.cpp CUDA | 0.356 (1576) | 1.321 (1606) |
| Ollama, `raw` (561 and 2070 tokens) | 0.349 (1607) | 1.313 (1577) |

Ollama's `prompt_eval_count` is 595 instead of 561 without `raw` (2104 instead of 2070 for the long text): it applies the chat template of the model, 34 tokens, to a
completion request. That, not a speed difference, is why Ollama "counted 34 more tokens"; the table of the second pass divided a larger token count by a time that
covered more work. **With identical tokens fLLM's CUDA prompt of the 8B model is 7 to 9 % behind llama.cpp and Ollama**; the cause measured above is the Q4_K GEMM
at 79 % of cuBLAS float16 under the same power limit. A prompt chunk of 256 tokens instead of 512 was 3.4 % faster for one prompt (1.342 against 1.389 s; the fp32
intermediate of the feed-forward is 29 MB per matrix at 512 rows and then fits the 32 MB L2 cache) and equal for four prompts, so the default stays.

**What was changed on CUDA.** The blocks of `qgemm4k` / `qgemm6k` were numbered with the row blocks of the weight matrix varying fastest, so the whole weight matrix
streamed through the 32 MB L2 cache between two token tiles of the same rows and was read from memory once per token tile. They are now numbered token tile first
(`QG_TOKFAST`, `-DQG_TOKFAST=0` for the old order; the arithmetic of a block is unchanged). Three alternating pairs of bursts: 56.4 / 55.7 / 55.3 tok/s against
55.9 / 54.8 / 54.2 before (+1.5 %), the TTFT of the first prompt about 3 % shorter; `selftest-gpu --device cuda:0`: 1643 checks, 0 failed. With only two token tiles of
256 per 512-token chunk the effect on CUDA is small. **Greedy text**: with `FLLM_CUDA_NO_AUTOTUNE=1` the first 64 tokens of two prompts are identical with and without the
change (the arithmetic of a block did not change). With the tile autotuner on, the tile a process picks depends on timing noise and, through split-K, changes the order of
the fp32 sums: the old build wrote the same text in 7 of 7 processes, the new one in 5 of 8 and another continuation of the same first words in the other 3 (not examined
which is closer to the f64 reference); the effect belongs to the tuner, not to the order of the blocks.

**Vulkan on the NVIDIA card, 8B prompt: the bottleneck and a 25 % gain.** The same token ids, `vulkan:1`, one run after the other, GPU 51 to 67 degrees C,
llama.cpp's Vulkan build is b11988:

| model | prompt tokens | fLLM before | **fLLM after** | llama.cpp Vulkan |
|---|---|---|---|---|
| Llama-3.1-8B Q4_K_M | 561 | 0.641 s (875 tok/s) | **0.522 s (1074)** | 0.435 s (1291) |
| | 2121 | 2.379 s (891) | **1.896 s (1119)** | 1.532 s (1384) |
| | decode tok/s | 41.3 | 41.2 | 39.0 |
| Llama-3.2-3B Q4_K_M | 561 | 0.249 s (2254) | **0.232 s (2417)** | 0.192 s (2922) |
| | 2121 | 0.901 s (2355) | **0.826 s (2567)** | 0.707 s (3000) |

(+25 % on the 8B model, +9 % on the 3B model; the first 24 tokens of the check prompt are identical before and after on both; two runs of each differed by less than
1 %. The table was measured with the new shaders loaded through `FLLM_VK_SHADER_DIR`; the program built from this tree with them compiled in, a later session with the card
at 47 degrees C, gave 0.503 / 0.515 s for 561 tokens and 1.811 / 1.855 s for 2121 (1116 / 1171 tok/s, two runs) against 0.623 / 0.635 s and 2.319 / 2.342 s for the old
build of the same session, and `selftest-gpu --device vulkan:1` with it: 1153 checks, 0 failed, 272 skipped as unsupported.) With `FLLM_VK_PROFILE` the matrix products (`mm_q4_k_cw`, `mm_q6_k_cw`) are 70 % of the GPU time of the prompt before and 74 % after. The cooperative-matrix units
are not the limit (`FLLM_VK_BENCH_LINEAR`: 25 to 29 TMAC/s on registers; the products reached about 8.5 TMAC/s before and 10.5 after). Taking parts of the shader away
one at a time (time of the 2121-token prompt, before the changes) shows where the time went:

| removed from `mm_coopmat_w.comp` | prompt | change |
|---|---|---|
| nothing | 2.35 s | |
| the global loads of the packed weights and their scales (replaced by arithmetic) | 1.51 s | -36 % |
| the matrix multiply-adds | 1.83 s | -22 % |
| the dequantization and the store of the weight tile | 2.07 s | -12 % |
| the global loads of the activations | 2.16 s | -8 % |
| the store of the activations | 2.37 s | 0 % |
| (a 128 x 128 tile instead of 128 x 64, to halve the dequantization per product) | 3.24 s | +38 % |
| (a 64 x 64 tile, compiled with `-O0`) | 2.36 s | 0 % |

So the tensor cores wait for the weights, and two things were wrong with how they arrive. (1) **Workgroup order**: the row blocks varied fastest, so for one
512-token chunk (eight token tiles of 64) the 33 MB of a feed-forward weight matrix streamed through the L2 cache eight times; the workgroups are now numbered token
tile first (2.353 -> 2.085 s). (2) **The scale words were loaded and turned into floats inside the loader of the next K step**, so the warp stalled on the load
right in front of the matrix multiply-adds instead of overlapping with them (without these loads the prompt took 1.58 s). The raw words are now kept in registers
and converted after the products of the step (2.085 -> 2.03 s), and the scale and minimum words of a Q4_K super-block, which serve four K steps, are loaded once per
super-block as one `uvec4` instead of three scalar loads per step (2.03 -> 1.84 s). Q6_K got the same split between loading and decoding (1.908 -> 1.896 s).

**What is left on Vulkan** (19 to 20 % behind llama.cpp's prompt on the 8B model, 14 % on the 3B model): the matrix products are still 74 % of the prompt, at about
21 TFLOPS (18 before, 32 for cuBLAS); the loads of the activations (8 %) and of the packed weights (5 %) are not fully hidden, the dequantization and the weight store
cost 12 %, and larger tiles are slower (probably register pressure; not examined). The card also offers `VK_NV_cooperative_matrix2`, which llama.cpp's Vulkan build can
use for quantized tiles (which path it took was not checked); fLLM uses the portable `VK_KHR_cooperative_matrix` with a shared-memory tile and has not tried a
coopmat2 port. `glslc` 2026.1 with `-O` gave wrong results for 64-row tile variants of the shader where `-O0` was right (only the 128 x 64 tile ships and it is
checked by the self-test).

## AMD Radeon 840M laptop

Llama-3.2-3B / Llama-3.1-8B Q4_K_M. Prompt tok/s / decode tok/s. The 840M has 4 compute units and takes about 5 GB of the 14 GB for a model,
so the 8B does not fit and every engine splits it between GPU and CPU.

| Engine, backend | 3B | 8B |
|---|---|---|
| FastFlowLM, **NPU** (own model files) | **306** / **31.2** | **207** / **14.0** |
| llama.cpp, ROCm (`HSA_OVERRIDE_GFX_VERSION=11.5.1`) | 300 / 20.1 | not run |
| llama.cpp, Vulkan | 287 / 28.6 | 124 / 13.2 |
| Ollama, ROCm (same override) | 224 / 15.5 | not run |
| **fLLM, Vulkan (native)** | 213 / 28.4 (2026-10-30, second pass: 265 / 29.5) | 75 / 8.5 (second pass: 98 / 15.0) |
| fLLM, HIP (ROCm) | 157 / 22.0 | 67 / 9.8 |
| fLLM, CPU | 146 / 16.7 | 65 / 7.8 |
| Ollama (CPU; it does not take `gfx1153`) | 122 / 19.0 | 51 / 8.7 |
| llama.cpp, CPU | 112 / 19.0 | 47 / 8.7 |

Reading: on this small iGPU the NPU is fastest, llama.cpp's Vulkan and ROCm paths come next, fLLM's native Vulkan is on par for decode of the 3B (the 8B,
which is split between GPU and CPU, is 36 % behind) and 25 to 40 % behind for the prompt. All of these beat the laptop's own CPU for the prompt; for
decode the CPU reaches 55 to 95 % of the GPU paths. The numbers say nothing about a
Ryzen AI Max (Strix Halo: 8 to 10 times the compute units and twice the memory bandwidth); it was not available.

## Intel Core Ultra 5 235U laptop (Windows 11, no discrete GPU)

Measured 2026-10-30 with the Windows cross build of fLLM (`fllm-rs.exe`, features `rust-gpu,vulkan`, version 0.1.12 plus the changes of that day),
`scripts/bench_compare.py` on Windows (python 3.12), Q4_K_M files, 64 new tokens (not 128), 3 requests per row, medians, one request at a time, context 4096.
Machine: Core Ultra 5 235U (2 performance + 8 efficiency + 2 low-power cores, 14 threads, AVX2 and AVX-VNNI, no AVX-512), 32 GB RAM, Intel Graphics
(Arrow Lake-U iGPU, Vulkan 1.3, driver 32.0.101.8991, memory shared with the system), Intel AI Boost NPU. Prompt tok/s / decode tok/s; the prompt rows are
about 111 tokens (60 words) and 545 tokens (380 words).

| Model | Device | prompt 111 tokens | prompt 545 tokens | decode (545-token prompt) |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct Q4_K_M | CPU | 125 | 196 | 29.0 (20.6 in the short-prompt run) |
| Qwen2.5-0.5B-Instruct Q4_K_M | **Vulkan (native, iGPU)** | 434 | 625 | 49.2 |
| Llama-3.2-1B-Instruct Q4_K_M | CPU | 117 | 149 | 20.9 (22.7 in the short-prompt run) |
| Llama-3.2-1B-Instruct Q4_K_M | **Vulkan (native, iGPU)** | 229 | 411 | 29.9 |

Reading: the iGPU is 1.5 to 2.8 times faster than the CPU for the prompt and 1.4 to 2.4 times for decode. CPU decode varies between runs on this hybrid processor
(the same request gave 20.6 and 29.0 tokens/s for the 0.5B model, depending on which core types the worker threads landed on; `--pin-cores` and `--threads` were not tuned).
The built-in `fllm-rs bench` (256-token prompt, chat endpoint, Qwen2.5-0.5B) gave 247 prompt tokens/s on the CPU and 1273 on the Vulkan iGPU; its prompt is shorter and it times
differently, so do not compare it with the table. The NPU path (OpenVINO, prefill matmul offload only) was run through `selftest-gpu` only, not timed; no llama.cpp or Ollama
number exists for this machine.

## What the night changed in fLLM

The benchmarks and the tests that came with them found these, all fixed in the same state (`CHANGELOG.md`):

* Vulkan: a whole model step was one GPU job, and the driver ended it as "device lost" for a prompt of about 400 tokens on this iGPU (on Windows the
  2-second TDR does the same). A job now holds at most 1.5e11 multiply-adds.
* The memory plan sent feed-forward weights to the host when the whole model would have fitted with a shorter context (Llama-3.1-8B on an 8 GB
  card: 19 tok/s before, 45 after with CUDA; 10 to 14 before, 32 to 34 after with Vulkan).
* Vulkan prompt matrix shaders: cooperative matrices are 2.2 times faster on the NVIDIA card, the int8 dot product 22 % faster on the Radeon. The backend
  now times both once per device (a few milliseconds) and keeps the faster one.
* Vulkan decode: two matrix-vector rows per group on AMD instead of one (+12 % on the 840M).
* HIP/ROCm: first run on an AMD GPU, built for `gfx1153` with the Ubuntu packages (no rocWMMA needed since 2026-10-30).
  Dense models give the CPU's text; MoE models and host-streamed layers fail with "invalid argument" on this APU.

## AMD Radeon 840M laptop, second pass (2026-10-30): concurrent users, the 8B model, what did not help

Same laptop, same client (`scripts/bench_compare.py`, medians of 2 runs, 128 generated tokens, prompts of 60 and 380 random words = about 110 and 550 tokens; the
`agg` figures are all generated tokens of the simultaneous requests divided by the wall time **including the prompt phase**). The laptop was shared with other
jobs during the runs and the GPU is power-limited (about 17 W for the whole package, clock 1.4 - 1.65 GHz while busy): single runs of the same binary differ by
5 to 15 %, so read differences below that as noise. Before = the commit before this pass, after = this pass.

| Llama-3.2-3B Q4_K_M, total tok/s | 4 requests, 60 words | 8 requests, 60 words | 4 requests, 380 words | 8 requests, 380 words |
|---|---|---|---|---|
| fLLM Vulkan before | 22.2 - 23.5 | 11.4 - 12.8 | 14.1 - 14.5 | 9.5 - 9.7 |
| **fLLM Vulkan after** | 42.2 | 35.0 | 24.2 | 22.1 |
| fLLM HIP before | 46.9 | 24.4 | 26.0 | 13.0 - 17.5 |
| **fLLM HIP after** | 46.9 | 60.6 | 26.0 | 30.0 |
| llama.cpp Vulkan (measured earlier the same day) | 37.1 | 59.0 | 30.0 | 34.4 |
| llama.cpp ROCm | 27.9 | 38.1 | 17.9 | 16.5 |
| Ollama (Vulkan) | 36.0 | 38.1 | 18.2 | 18.5 |

A single request (3B, 380 words): Vulkan prompt 215 - 243 -> 265 tok/s, decode 29.4 -> 29.5; HIP prompt 208 -> 224 - 242 tok/s with the FP16-activation GEMM (the last measurement ran while other jobs loaded the laptop; one earlier run read 157), decode 22.0 unchanged; 8 requests of 380 words 30.0 -> 34.3 tok/s in total. Llama-3.1-8B Q4_K_M, Vulkan,
547-token prompt: prompt 74.6 -> 98.0 tok/s, decode 8.5 -> 15.0 (llama.cpp Vulkan 124 / 13.2; the two fLLM figures were measured twice with 3 runs each and agreed to 0.1).

What the numbers say, and how it was found:

* **Eight users were slow because 9 to 31 activation rows left the fast kernels.** A decode step of eight sequences plus speculative drafts has 9 or more rows. On
  Vulkan those went to the old `mm_<fmt>_i` kernels (4 to 5 ms per projection of the 3B model; `FLLM_VK_PROFILE=1` showed them as 67 % of the GPU time of a step with 8
  sequences), on HIP to the FP32 GEMV (1 ms per Q4_K and 3.9 ms per Q6_K projection at 8 rows; `FLLM_CUDA_PROFILE=1`, new). Vulkan now uses the tiled kernel from 9 rows on; HIP the
  int8-dot kernel up to 16 rows (0.37 ms and 0.67 ms at 8 rows). Speculative drafting was not the cause (8 requests with `--speculative off`: the same).
* **What is left on Vulkan** (8 requests, 380 words: 22 against llama.cpp's 34): a decode step with 8 rows costs about 150 ms of GPU time, of which the matrix-vector kernel
  is 95 ms (0.45 TMAC/s of int8 dot products; the 4096 x 4096 Q4_K prompt timing is 0.8 - 0.9 TMAC/s on zero data, lower on real data because of the power limit).
* **The 8B model now stays on the GPU.** The memory plan only counted the device-local Vulkan heap (5.1 GB of the 7.6 GB the GPU can address on this 14 GB laptop) and moved 21 of 32
  layers' feed-forward weights to the CPU. It now counts the host-visible heap too (see the changelog). With the system's other processes using 6 GB or more
  of the RAM the same binary was 40 % slower in some runs and the planner fell back to the CPU for some layers, so keep the machine quiet when measuring an 8B model.
* **`FLLM_VK_SUBMIT_EVERY`** (dispatches per submission, default 32), 3B decode, 3 runs each, tok/s: 0 (one submission per token) 45.0 / 42.0 / 43.6; 16: 50.1 / 50.1 / 53.2;
  32: 48.4 / 51.1 / 46.9; 64: 48.8 / 42.2 / 53.3; 128: 46.1 / 48.6 / 43.7. One submission per step is clearly the worst (as on the NVIDIA card), 16 to 64 are the
  same within the noise; the default stays 32. (These short 32-token runs read higher than the 28 tok/s of the long runs above: the GPU clocks up for a burst.)
* **Tried without gain (kept out of the code):** a 16-byte-per-read shared-memory layout of the tiled prompt kernel (11.3 - 11.7 against 10.3 - 10.7 ms, slightly slower: the kernel is not
  limited by the number of shared-memory instructions); wave32 for all kernels (`RADV_PERFTEST=cswave32`: prompt 175 - 200 against 200 - 225 tok/s); wave32 for the
  cooperative-matrix kernel (17 against 14 ms); work-group size 32 / 64 / 128 / 256 and 1 / 2 / 4 rows per group for the matrix-vector kernel at 8 requests (all inside the noise);
  on HIP, decoding every quantized weight once into a FP16 matrix before the matrix-core GEMM (11.9 ms per Q4_K projection of a 500-token prompt without it, 16.1 ms with it: the GEMM is
  limited by its own structure, not by the weight decoding); Vulkan cooperative matrices with the weights dequantized to FP16 in shared memory: 14 ms against 10 ms for the integer dot
  product; removing the decoding and the activation conversion from that shader still left 8.4 ms, so the f16 cooperative-matrix route cannot beat the integer-dot route here
  (both have the same peak rate on RDNA 3.5; only an int8 matrix-core kernel would, and the per-block scales of the K-quants make that a larger rewrite).
* **Not done:** the prompt gap to llama.cpp (265 against 293 tok/s on the 3B, 98 against 124 on the 8B) and the HIP prompt (about 230 against llama.cpp ROCm's 298). The decode kernels of 9 to 16 rows (the 8-request gap above) and the int8 matrix-core question are in the third pass below.

## Third pass (2026-10-30, evening): small-batch kernels, the matrix units, the memory plan

Same two laptops. New: `FLLM_VK_BENCH_LINEAR=1` times typical projections once at the first projection (random weights, several copies rotated so that no cache holds them, best of three runs of
twelve products) and prints `ms / TMAC/s / GB/s` per number of activation rows. All numbers below come from it unless a table says otherwise; the clock of the 840M varies by run (power limit), so
compare columns of one run and read differences below 10 % as noise.

### Radeon 840M: matrix-vector kernels for 1 to 16 rows

Before this pass the matrix-vector shaders served up to 8 rows and the tiled int8 kernel (`mmq_<fmt>_i`) everything above. The tiled kernel costs the same for 9 as for 64 rows (a Q4_K
8192 x 3072 weight: 1.9 ms for 9 .. 32 rows, 2.0 ms for 64: it is limited by decoding the weights, 0.12 TMAC/s at 9 rows). Eight decoding sequences plus a speculative draft are 9 to 16 rows, so the
default case of eight users sat on the slow side. Now the matrix-vector range is 1 to 16 rows (without tensor cores), and the Q4_K shader got a row-group variant. ms per product:

| rows | 1 | 2 | 3 | 4 | 6 | 8 | 9 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Q4_K 8192x3072, before | 0.209 | 0.248 | 0.305 | 0.364 | 0.547 | 0.803 | 1.889 | 1.882 | 1.896 |
| Q4_K 8192x3072, after | 0.195 | 0.189 | 0.230 | 0.238 | 0.311 | 0.375 | 0.446 | 0.553 | 0.679 |
| Q4_K 3072x3072, before / after | 0.091 / 0.097 | 0.104 / 0.081 | 0.110 / 0.088 | 0.131 / 0.091 | 0.202 / 0.110 | 0.279 / 0.135 | 0.653 / 0.150 | 0.655 / 0.191 | 0.666 / 0.229 |
| Q6_K 3072x8192, before / after | 0.264 / 0.252 | 0.266 / 0.260 | 0.279 / 0.294 | 0.316 / 0.335 | 0.420 / 0.447 | 0.536 / 0.573 | 3.448 / 0.520 | 3.446 / 0.682 | 3.449 / 0.740 |
| Q4_0 8192x3072, before / after | 0.283 / 0.242 | 0.288 / 0.255 | 0.299 / 0.273 | 0.324 / 0.300 | 0.420 / 0.421 | 0.529 / 0.536 | 1.742 / 0.665 | 1.741 / 0.905 | 1.702 / 1.220 |
| Q8_0 3072x3072, before / after | 0.156 / 0.144 | 0.145 / 0.146 | 0.148 / 0.149 | 0.153 / 0.152 | 0.184 / 0.189 | 0.224 / 0.236 | 0.974 / 0.289 | 1.049 / 0.368 | 1.078 / 0.487 |

The Q4_K product now runs at 0.13 / 0.26 / 0.41 / 0.54 / 0.60 TMAC/s for 1 / 2 / 4 / 8 / 16 rows (before: 0.12 / 0.20 / 0.28 / 0.25 / 0.22, the last through the tiled
kernel); the peak of the integer dot product on this GPU is 2.6 TMAC/s (measured below), the tiled prompt kernel reaches 0.8 - 0.85. What it took, in the order it was found (the ISA from `RADV_DEBUG=shaders` showed
about 330 instructions for 512 multiply-adds): (1) the sum of the quantized activations of a group, which the additive term of Q4_K needs, was computed again by every invocation (8 of the
24 dot products per block and column): the prepass `quant_act_q8` writes `d * sum(q)` per block now; (2) accumulating dot products (`OpSDotAccSat`) instead of dot product + add; (3) the work-group
reduction in shared memory (233 LDS instructions, a third of the shader at K = 3072) disappears when every group of 8 invocations owns its rows (`mv_q4_k_g`); (4) groups start at different blocks:
row strides that are multiples of a power of two put the concurrent reads of a step on one memory channel (the row-group variant of Q6_K, 8192 columns, was 3.4 times slower without it; it did
not help Q6_K and is not used for it). The row-group kernel is slower than the old layout for 1 and 2 rows (fewer loads in flight), so those keep the old one.
Q6_K and the other formats gain only from the larger range (9 to 16 rows 3 to 7 times faster); their 3 .. 8 row speed is unchanged because it is limited by decoding the weights.

Whole model (`scripts/bench_compare.py`, medians of 2 runs, 128 new tokens, total tok/s of all requests including the prompt phase, native Vulkan, Radeon 840M, the machine otherwise idle):

| Llama-3.2-3B Q4_K_M | 1 request, 60 words: decode | 4 requests, 60 words | 8 requests, 60 words | 1 request, 380 words: prompt / decode | 4 requests, 380 words | 8 requests, 380 words |
|---|---|---|---|---|---|---|
| before this pass | 32.4 | 43.7 | 36.0 | 264.5 / 29.6 | 24.5 | 21.8 |
| after | 35.0 | 61.4 | 59.0 | 264.6 / 32.5 | 30.0 | 31.0 |
| llama.cpp Vulkan (earlier today) | | 37.1 | 59.0 | | 30.0 | 34.4 |

Llama-3.1-8B Q4_K_M (all layers on the GPU, 380-word prompts): one request 96.6 -> 100.3 tok/s prompt and 14.4 -> 15.2 decode; 8 requests 9.6 -> 14.6 tok/s in total (the prompt phase dominates: median
time to the first token 43 s for eight 545-token prompts). The prompt rate itself is unchanged by this pass (the same kernels), the 3B prompt gap to llama.cpp (265 against 293) is still open.

### Int8 matrix cores (WMMA) on the 840M: measured, not built

The note of the second pass said that only an int8 matrix-core kernel could beat the integer dot product. RADV exposes `16x16x16 I8*I8+I32` cooperative matrices on this GPU. `FLLM_VK_BENCH_LINEAR=1` now
measures the raw rates on registers (the fragments come from shared memory, nothing else is read), TMAC/s, three identical repetitions:

| unit | 32 x 32 subgroup tile (4 products per 16-deep step) | 64 x 64 subgroup tile (16 products per step) |
|---|---|---|
| float16 cooperative matrices (float32 accumulators) | 1.63 | 2.55 |
| **int8 cooperative matrices (int32 accumulators)** | 2.04 | 2.50 |
| int8 matrices + per quantization group: convert the int32 accumulator, multiply by a row-scale and a column-scale matrix, add (what a K-quant tile must do) | 1.56 | 1.67 |
| int8 dot product (`OpSDotAccSat`, four independent chains) | 2.60 | |

So on this RDNA 3.5 part the int8 matrix unit has **the same peak as float16 (2.5 TMAC/s) and as the dot product (2.6)**; it is not twice as fast, and the per-group scaling of a K-quant costs a third of it. A
kernel built on it cannot beat the tiled dot-product kernel (0.85 TMAC/s) by more than the margin that kernel itself loses to decoding, and the float16 matrix-core experiment of the second pass (14 against 10 ms,
the same peak) showed that this margin is not there. **No int8 matrix-core kernel was written**: the measured rates do not support it on this GPU, and the planner keeps choosing between the cooperative-matrix and the dot-product tile with the
existing timing at the first prompt. The same benchmark prints the shapes of a device (an RTX 2000 Ada offers int8 only as 16 x 16 x 32, which the benchmark shaders do not use; an RDNA 4 or Xe2 device could show a 2x
int8 rate: run the benchmark there before writing anything). HIP uses the same WMMA unit (`v_wmma_i32_16x16x16_iu8`); it was not measured separately, the conclusion follows from the identical hardware. The HIP prompt gap (about 230 against llama.cpp ROCm's
298 tok/s, whose quantized kernels use the dot product, not matrix cores) would need a dot-product tiled kernel like the Vulkan `mmq_<fmt>_i` ported to HIP; that was **not done**.

### RTX 2000 Ada (Vulkan): matrix-vector range, Q4_K loader, Q6_K

Matrix-vector kernels against the cooperative-matrix tile (8192 x 3072 Q4_K, ms): 6 / 8 / 9 / 12 / 16 rows 0.285 / 0.397 / 0.270 / 0.274 / 0.276 before (the tile from 9 rows), 0.134 / 0.159 / 0.160 / 0.214 / 0.235 with the row-group
kernel for 6 to 16 rows. Where the matrix-vector kernels lose they keep the old range: a per-format table gives 16 rows to Q4_K, 12 to Q6_K and Q8_0 and 8 to the others (Q4_0 at 12 / 16 rows: 0.28 / 0.38 ms as
matrix-vector against 0.24 / 0.25 with the tile). Whole model, Llama-3.2-3B, 8 requests of 380 words: 148.4 -> 162.4 tok/s in total (8 requests of 1500 words 83.7 -> 81.7, within noise); Llama-3.1-8B 73.0 / 72.7 and 30.4 / 31.2.

Q4_K loader of the wide tile (`mm_q4_k_cw`; one K step of 64 is one pair of scale groups, an invocation reads 16 bytes of qs with one wide load and the scales, minimums and d / dmin of the pair once, instead of five
loads per chunk of 8 weights): isolated, 64 tokens: 8192 x 3072 5.0 -> 5.7 - 6.3 TMAC/s, 3072 x 3072 3.7 -> 5.5, 32768 x 3072 5.8 -> 6.3. From 128 tokens on the tile runs at 7.7 - 8.6 TMAC/s (128) and 9.9 - 10.8 (512 tokens), about
20 TFLOPS, which is the rate of this card's tensor cores for float16 products with float32 accumulation (GeForce parts run those at half rate), so the loader cannot help there. Whole model: prompt of 380 words 2274 -> 2316 tok/s (3B), 835 -> 853 (8B), 1500 words
2959 -> 2964 and 1127 -> 1156: **+0 to 3 %, inside the run-to-run noise**. A Q4_K_M model is about a third Q6_K (and some Q5_K / Q8_0) by weight, which still use the generic loader. The "roughly 14 TFLOPS limited by the weight fetch"
of the earlier note is 11 - 13 TFLOPS at 64 tokens and about 20 at 512 tokens in isolation now; the distance to llama.cpp's matmul that note mentioned is not in the loader.

Q6_K: the claim that its decode streams at 155 against 230 GB/s for Q4_K did not reproduce in isolation. The vocabulary projection (128256 x 3072, 323 MB) streams at 233 - 235 GB/s with 1 and 2 rows, the Q4_K one at 229 GB/s; the
dip is at 3 to 12 rows (Q6_K 160 -> 59 GB/s, 0.6 - 0.9 TMAC/s against Q4_K's 1.4 - 1.7 TMAC/s), where decoding the 6-bit weights is the limit. A cheaper decode (a sign trick that saves a third of the instructions), a row-group variant and
the larger range were tried: only the range change (9 .. 12 rows) helped; neither changed the 3 .. 8 row speed on the 840M or on the RTX.

### Memory plan under memory pressure

Measured on the 14 GB Radeon 840M laptop (Llama-3.1-8B Q4_K_M, 5.0 GB of weights; another process holds N GB; two 380-word prompts after the start; the 17-word vocabulary of the prompt makes the
n-gram speculation accept a lot, so read the decode column relatively):

| RAM available at start | plan | prompt tok/s | decode tok/s |
|---|---|---|---|
| 13.6 GB | all 32 layers on the GPU, context 10256 | 97 / 106 | 29.9 / 32.8 |
| 7.7 GB | all 32 layers, context 9920 | 96 / 105 | 26.1 / 28.9 |
| 5.8 GB | **17 of 32 layers**, the feed-forward weights of the other 15 stay on the host | 76 / 99 | 12.7 / 9.5 |

The plan is deterministic for a given figure; what moved between runs was the figure (page cache, a browser tab). The planner now rounds the memory it may use down to steps of 256 MiB and logs
`memory for the plan: X MiB free on <device> (device reports Y MiB, clamped to the free system memory), taken as Z MiB`, so a small fluctuation does not flip a plan from "everything on the device" to "15 layers on the CPU"
(2.5 to 3 times slower decode) unless it crosses a step. It does not invent memory: when the weights, a context of at least 4096 tokens and the scratch memory (about 6 GB for the 8B model) do not fit, the plan still moves
feed-forward weights to the host (on this iGPU: to the CPU), and the decode speed drops by that factor; `--ctx N` trades the other way. On the 8 GB RTX 2000 Ada the same 8B model
plans all 32 layers with a 10320-token context from an empty card (budget 7.36 of 8.59 GB). Not measured: an 8 GB card with another process holding VRAM (the card was free), a CUDA run of this plan test.

### Not done in this pass

* An int8 matrix-core kernel (Vulkan or HIP): see above, the measured peak gives nothing to win on the 840M.
* The HIP prompt gap (230 against 298 tok/s) and the Vulkan 3B prompt gap (265 against 293): both need a faster dot-product tiled kernel, not matrix cores. The Vulkan one is at 0.8 - 0.85 of a 2.6 TMAC/s peak.
* Q6_K at 3 to 12 rows (decode-bound); a block-wide activation scale (Q8_K style) would take a quarter of the arithmetic out of the Q4_K / Q6_K kernels but changes the numerics of every projection.
* (Update 2026-10-31: the HIP prompt gap is closed and the Vulkan one is smaller, see the fourth pass below.)
* One laptop per vendor, one session each. Not run on Intel, Apple or Arm GPUs: the matrix-vector range of 16 rows is the default for every vendor except NVIDIA, measured on the Radeon 840M only.
* An unexplained intermittent self-test failure: in 2 of the first 4 full `selftest-gpu --device vulkan` runs of the new build on the Radeon laptop one to three fast-kernel checks failed (`fp8b a16 384x1024 tiles 128x128 batch 3 +bias`: one wrong element, the scalar kernel, which this pass did not touch); the next 3 full runs of the same binary, 3 of the previous build and 4 concurrent `--only linear` runs (two processes at once, both builds) had 0 failures. The laptop is shared with other agents' jobs, so a concurrent GPU job or a latent barrier hazard of the shared-input path may be behind it; it was not found.
## Fourth pass (2026-10-31): prompt processing on the Radeon 840M

The open item of the passes above: the prompt on the Radeon 840M was behind llama.cpp (3B 265 against 293 tok/s on Vulkan, about 230 against 298 on ROCm; 8B on Vulkan 98 against 124). Same laptop
(Ryzen AI 5 PRO 435, Radeon 840M `gfx1153` with 4 compute units, 14 GB shared, Ubuntu 26.04, Mesa 26.0.8 RADV, ROCm 7.1), same client (`scripts/bench_compare.py`, 380-word prompt = 546 tokens,
64 new tokens), the configurations of a table run one after the other in one session. The laptop was shared with other jobs and its GPU clock depends on temperature: the same binary read 232 to 264 tok/s
in different hours, so compare only numbers of one table. Runs that overlapped with a foreign build or self test were repeated (one 8B Vulkan run read 98.7 / 11.8 tok/s that way and is left out).

### Result

Prompt / decode tok/s, medians (3B: 5 runs, 8B: 3 runs; "before" is the commit this work started from):

| Model | engine | before | after | llama.cpp (same session) |
|---|---|---|---|---|
| Llama-3.2-3B Q4_K_M | fLLM Vulkan | 241 / 32.7 (repeat 236 / 32.3) | **270 / 34.0** (repeat 269 / 34.1) | Vulkan 290 / 28.6 |
| Llama-3.2-3B Q4_K_M | fLLM HIP | 226 / 22.0 | **307 / 22.0** | ROCm 303 / 20.1 |
| Llama-3.1-8B Q4_K_M | fLLM Vulkan | 98.5 / 15.6 (repeat 98.2) | **106 / 15.6** (repeat 106.1) | Vulkan 125 / 13.2 |
| Llama-3.1-8B Q4_K_M | fLLM HIP | 94.7 / 6.9 | **129 / 7.0** | ROCm 130 / 10.0 |

HIP now equals llama.cpp's ROCm on both models. **Vulkan does not reach llama.cpp's prompt speed: 7 % behind on the 3B and 15 % on the 8B** (decode is ahead in both). In an earlier, cooler hour of the same day
the Vulkan 3B read 263.6 -> 311.0 and the HIP 3B 258.9 -> 348.5 tok/s (before -> after, 2 runs, no llama.cpp in that session), so the ratio, not the absolute number, is what to take from these tables. The text of
greedy decoding is the same before and after (four prompts of 6 to 546 tokens, 48 tokens each, both backends). `selftest-gpu --device vulkan` 0 failed in the exact and in the fast pass (also with
`FLLM_VULKAN_NO_TUNE=1`, which forces the cooperative-matrix path), `--device hip:0` 0 failed (976 + 1365 checks).

Concurrent requests and decode did not regress (Llama-3.2-3B Q4_K_M, 128 new tokens, medians of 2 runs, total tok/s of all requests including the prompt phase; decode tok/s of one request in the first column):

| | 60 words: 1 request (decode) | 4 requests | 8 requests | 380 words: 1 request (prompt / decode) | 4 requests | 8 requests |
|---|---|---|---|---|---|---|
| Vulkan before | 34.2 | 59.6 | 58.6 | 263.6 / 31.8 | 29.4 | 31.2 |
| Vulkan after | 35.3 | 63.2 | 60.7 | 311.0 / 34.1 | 33.5 | 35.1 |
| Vulkan before, repeat | 35.1 | 62.2 | 58.7 | 263.7 / 32.1 | 30.3 | 31.8 |
| Vulkan after, repeat | 35.6 | 64.1 | 62.6 | 311.6 / 34.6 | 34.1 | 35.2 |
| HIP before | 22.6 | 49.2 | 64.7 | 258.9 / 22.0 | 29.1 | 34.2 |
| HIP after | 22.6 | 51.8 | 68.8 | 348.5 / 22.0 | 33.3 | 40.1 |

### Where the time went (measured before changing anything)

**Vulkan, 460-token prompt, `FLLM_VK_PROFILE=1`, share of the GPU time:** the tiled int8 kernel `mmq_q4_k_i` 74.5 % (8.5 ms per call), `mmq_q6_k_i` 12.9 %, the scalar prompt attention 7.4 % (5.1 ms per call),
everything else 5 %. After this pass: `mm_q4_k_cx` 75.3 % (7.5 ms per call), `mmq_q6_k_i` 14.5 %, `attn_prefill_cm_d128` 4.1 % (2.5 ms per call). The 8B model: 78.4 % / 15.5 % / 2.5 %.

**Why the int8 dot-product kernel stops at 0.86 TMAC/s although the raw rate is 2.6** (Q4_K 8192 x 3072 weight, 512 tokens, `FLLM_VK_BENCH_LINEAR=1`; shader variants through `FLLM_VK_SHADER_DIR`
with parts of the kernel removed; RADV's ISA dump, `RADV_DEBUG=shaders`, for the instruction counts):

| variant of `mm_q.comp` | TMAC/s |
|---|---|
| as shipped (per K step of 32: 256 dot instructions + 128 conversion / scale / offset instructions + about 150 for loading and decoding + 62 LDS reads) | 0.86 |
| without the scale / offset arithmetic after the dot products | 1.07 |
| without the global loads and the decoding of the weights | 1.02 |
| without the shared-memory reads (constants instead) | 0.96 |
| without those three | 1.55 |
| without loads and scale arithmetic | 1.24 |
| `RADV_PERFTEST=cswave32` (wave32 for everything) | 0.76 |
| 8 x 8 outputs per invocation (237 registers, 2 waves per SIMD) | 0.62 - 0.69 |
| address arithmetic of the loader computed before the loop; loads issued before the arithmetic and decoded after it; K step of 64; 64 / 128 / 256-row and 64 / 128-token tiles | 0.81 - 0.90 (no change beyond noise) |

The kernel issues about 670 instructions per 256 dot products; every one of them occupies the vector unit, and the dot product itself is a third of them. There is no single culprit to remove and the
conversion and scaling of a K-quant group cannot be skipped, so the integer-dot route ends near 1.0 TMAC/s here. The float16 matrix units have the same peak (2.5) but need far fewer instructions per
product, which is why the cooperative-matrix route was worth a second look (the earlier "no faster" verdict compared the peak rates, not what the kernels get).

**HIP** (`hip_gemm.cuh`; standalone timing of the GEMM, Q4_K 8192 x 3072 weight, 512 tokens, ms): as shipped 14.7 (0.87 TMAC/s); without the activation loads 11.6; without the weight loads 10.0; without both
7.7; without both and without the matrix instructions 2.7. The weight decoding was not the cost (replacing it by a constant read changed nothing); the latency of the global loads of the next step
was, with one workgroup per compute unit to hide it. The compiler also held the fragments of all four 16-wide K slices of a step in registers (224 VGPRs, 4 waves per SIMD, 55 KB of LDS: one
workgroup per CU).

### What changed

1. **HIP: the matrix-core GEMM on RDNA3** (`hip_gemm.cuh`, `common.cuh`). The loop over the K slices of a step is no longer unrolled (224 -> 149 VGPRs), the LDS tiles are single buffered (27 KB; the second
   barrier per step is the price) so that two workgroups share a CU, and the Q4_K / Q6_K decoders read the 16 quantized bytes of a run with one 16-byte load and extract the nibbles word-wise instead of 16 byte loads.
   Q4_K 8192 x 3072, 512 tokens: 14.7 -> 8.6 ms (0.87 -> 1.50 TMAC/s); Q6_K 3072 x 8192: 16.3 -> 14.3 ms; 128 tokens: Q4_K 1.41 TMAC/s. Step by step (ms): not unrolled 11.2, + single buffer 8.9, + vector
   loads 8.4 - 8.6. Other architectures (CDNA, RDNA4) keep the old structure (not run). `FLLM_CUDA_PROFILE=all` is new: wall time between consecutive launches per operation (device synchronised at every launch).
   With it the HIP prompt of the 3B model was 85 % projections, 9 % attention (`attention4`, 6.4 ms per call), 2 % norms.
2. **Vulkan: the cooperative-matrix prompt attention on AMD** (`attn_prefill_cm_d128`): the kernel needs 32-wide subgroups; RDNA's default for compute is 64, so it was NVIDIA-only. It is now pinned to 32 with
   `VK_EXT_subgroup_size_control` on AMD as well. Per layer, 460-token prompt: 5.1 -> 2.5 ms (the 3B prompt +2 to +4 % on its own). `FLLM_VK_ATTN_COOP=0` brings the scalar kernel back.
3. **Vulkan: a cooperative-matrix GEMM for Q4_K on AMD** (`mm_q4_k_cx`, its own file `mm_q4_k_cx.comp`, derived from `mm_coopmat_w.comp` as it was before the NVIDIA loader rewrite). The wide kernel `mm_q4_k_cw` (NVIDIA) at subgroup 32 reached 0.72 TMAC/s; its ISA showed 255 registers, 8-byte
   LDS reads (`f16vec4` tiles) and one-by-one half conversions. Steps (same weight, 512 tokens): `uvec4` tiles and `packFloat2x16` 0.82; K slices not unrolled (111 registers) 0.90; 64 x 128 tile instead of
   128 x 64 (every decoded weight serves 128 tokens) with the epilogue staged inside the weight tile 0.94 - 0.97 (the int8 kernel: 0.86); the byte-wise `v_cvt_f32_ubyte` extraction changed nothing. The pipelines of
   the cooperative-matrix GEMMs ask for subgroup 32 on AMD too (`FLLM_VK_COOP_SG64=1` keeps 64). It is planned for Q4_K only, from 128 tokens on, K a multiple of 64 and at most a quarter of the last 128-token tile empty;
   the device-wide timing at the first prompt still decides between it and the integer dot product (8.8 against 8.9 ms for 4096 x 4096 Q4_K, 512 tokens, on this laptop, so it is chosen), and every other
   format and batch keeps `mmq_<fmt>_i`. The NVIDIA kernel `mm_<fmt>_cw` is not touched (separate shader file). After the rebase onto the NVIDIA rewrite (weights loaded ahead of the tensor cores): RTX 2000 Ada Vulkan, 546-token prompt, before -> after 2448 / 2422 -> 2417 / 2438 tok/s (3B), 1069 -> 1064 (8B), `selftest-gpu --device vulkan:1` 0 failed; Radeon 840M 3B 246 -> 268 tok/s on top of the attention commit (llama.cpp Vulkan 288 - 293 in the same hour), 8B 101 -> 106 (llama.cpp 125), `selftest-gpu` 0 failed.

### What did not help (kept out of the code)

* Vulkan int8 kernel: see the table above (loader hoisting, load / decode split, 8 x 8 outputs, wave32, tile sweeps).
* Cooperative-matrix kernel `cx`: loads of the next two steps held in two register sets (0.68: worse), loads issued before the barrier instead of after it (0.86), cache-warming loads two steps ahead (0.92), a Q6_K
  loader of the same shape (0.76 - 0.83 against 0.79 for the integer kernel: not kept, Q6_K stays on `mmq_q6_k_i`). With the loads, the decoding and the stores removed the kernel runs at 1.74 TMAC/s, so about
  half of its time is the exposed latency of the weight and activation loads plus the decoding: the next step would be a longer K step (128) per barrier, which needs 52 KB of shared memory and one workgroup per CU.
* HIP: a ring-rotated K start per workgroup (against memory-channel conflicts of the row stride) changed nothing; 64-token tile 10.2 ms against 8.6 for 128.

### Open

* Vulkan prompt: 7 % (3B) and 15 % (8B) behind llama.cpp. What is left: Q6_K (13 - 15 % of the time) at 0.79 TMAC/s, the loads and decoding of the cooperative-matrix kernel, the 34-token tail chunk of a
  546-token prompt (512 + 34: it costs as much as 14 % of the 512-token chunk because a tile of 64 tokens is mostly empty; llama.cpp has the same chunking), the attention (4 %).
* Not run: the new Vulkan code on NVIDIA and Intel; the HIP changes on CDNA and RDNA4; any Windows ROCm / Vulkan-on-AMD run. Q4_K models with Q5_K / Q8_0 tensors take the integer kernel.
* Self test: one full `selftest-gpu --device vulkan` run (fast pass) of about ten had 3 failed checks, directly after a `FLLM_VK_BENCH_LINEAR` run that ended in "Vulkan device lost"; the failing rows were not
  kept, and 3 full runs, 6 `--only linear` runs and 8 concurrent ones afterwards, with that build and the final one, had 0 failures. The known intermittent failure of the third pass may be the same thing.
* Unit tests: `cargo test backend::vulkan` has two failures that exist at the commit this work started from (`no_shader_is_orphaned` lists 24 shaders of CPU-only models, `plans_match_the_shader_headers`
  fails on the `ewise_scale` binding names); everything else passes, the planner test for AMD (`prefill_prefers_cooperative_matrices_then_integer_dot_then_f32`) was extended.

## Limits

* One machine per vendor, one run of each configuration (medians of three requests, but no repeated sessions); expect a few percent of noise.
* The first tables use one prompt length (546 tokens) and one request at a time; prompt lengths and 4 / 8 simultaneous requests are in the 2026-10-30 section (NVIDIA card only, 8 requests for the 3B model only; the AMD laptop has no such matrix here yet).
* Random-word prompts, not a quality test. Texts of fLLM and the CPU were compared separately (`scripts/gpu_test.py`) and agree on most prompts; where
  they differ it is at a near tie of two tokens.
* The 840M is a very small GPU. The NVIDIA card is a laptop part with 8 GB; models above about 7 GB of weights do not fit it.
* llama.cpp's ROCm binary and Ollama needed `HSA_OVERRIDE_GFX_VERSION` for `gfx1153`; without it they fall back to the CPU. FastFlowLM's models are not the same quantization.

## Release check against vLLM and SGLang (RTX 2000 Ada, 2026-10-31)

Llama-3.2-3B as the same 4-bit AWQ checkpoint, `scripts/bench_compare.py --prompt-words 60,380 --concurrency 1,4,8`, three runs per single-stream cell, fLLM from the CI build of the release commit (CUDA architectures 75, 80, 89, 120). Single stream: prompt tok/s / decode tok/s. Several requests: all generated tokens per second, from the first request sent to the last one finished.

| Engine | 60 words, 1 request | 380 words, 1 request | 60 words, 4 / 8 requests | 380 words, 4 / 8 requests |
|---|---|---|---|---|
| **fLLM, CUDA** | **4224** / **109.7** | **6078** / **107.2** | 376 / **658** | 287 / 426 |
| vLLM | 3146 / 95.0 | 5548 / 92.6 | 342 / 637 | 271 / 415 |
| SGLang | 3541 / 96.8 | 5659 / 94.9 | 352 / 646 | 276 / **432** |

Reading: with one request fLLM is ahead of both on prompt and decode speed. With four and eight simultaneous requests the three are within a few percent of each other (fLLM leads with short prompts, SGLang is 1.5 % ahead with eight medium prompts). One card, one model, short runs: differences of 3 % or less are noise.

## Tesla T4, FP16 checkpoints against vLLM (2026-11-28)

One Colab Tesla T4 (sm_75, 15 GB), fLLM built from commit 19d41d4 and vLLM 0.34.0 (`--dtype float16`, prefix caching off, `--max-num-seqs 8`), both
serving the Hugging Face checkpoint as it is (no GGUF), 4096 tokens of context, requests of exactly N new tokens (`ignore_eos`, `min_tokens`), greedy.
Single stream: median of three 256-token generations. Aggregate: 4 and 8 parallel requests of 200 tokens. Prefill: median of three prompts of 2211
(2341) tokens. One run per cell, the runs of a shared Colab machine vary by about 5 %.

| Qwen2.5-0.5B-Instruct, FP16 | single decode | 4 parallel | 8 parallel | prefill |
|---|---|---|---|---|
| fLLM before (BF16 weights, generic prompt GEMM) | 164 to 169 tokens/s | 296 | 592 to 601 | 2.2k to 2.3k tokens/s |
| fLLM now | 184 | 566 | 1152 | 17.3k |
| vLLM 0.34.0 | 167.5 | 650 | 1196 | 4.9k |

| granite-3.0-1b-a400m-instruct (MoE, 32 experts, top 8) | single decode | 4 parallel | 8 parallel | prefill |
|---|---|---|---|---|
| fLLM now | 133 | 265 | 529 | 8.0k |
| vLLM 0.34.0 | 10.8 | 17.6 | 25.5 | 103 |

What changed for the first table: BF16 weights are stored as FP16 on GPUs below sm_80 (`FLLM_BF16_AS_F16=0` keeps BF16); cuBLASLt takes dense FP16
weights from sm_75 (96 % of the GPU time of a prefill was the generic FP32 kernel); the tensor-core GEMV for dense FP16 weights runs on Turing too (two
m16n8k8 instead of one m16n8k16) from two tokens. Generated text with and without the tensor-core GEMV: identical for 60 tokens on four prompts.
vLLM's number for the MoE model is far below what its own dense run suggests and looks like a slow fallback path of that version on this GPU; it is
reported as measured, not as vLLM's best. For the MoE model the decode time is dominated by `moe_tc_kernel` (about 3 times the weight-bandwidth bound per
layer), which is the next target.

The same MoE model with its weights re-encoded while loading (`--quant`), measured in a second run on the same kind of machine: FP16 138 / 279 / 552 tokens/s
(single, 4, 8 parallel) and 8.5k prefill; Q8_0 282 / 536 / 1074 and 8.0k prefill, so the decode of the MoE layers follows the bytes read (twice as fast at half the
weight size) and the slow FP16-expert kernel only matters for unquantized MoE checkpoints. Q4_K_M was not measured: re-encoding 2.5 GB on the two CPU cores of the
runtime took longer than the run could wait.

A larger model on the same Tesla T4 (build of commit b4c0b57): Qwen2.5-7B-Instruct Q4_K_M (4.68 GB file), single stream 48.7 tokens/s, 4 parallel 134.8,
8 parallel 271.2 (aggregate), prefill 1129 tokens/s (about 16 TFLOP/s). The weights are read once per decoded token, so the bandwidth bound of the card
(320 GB/s nominal, roughly 250 GB/s reachable) is 53 to 68 tokens/s; the single-stream figure is about 90 % of the reachable bound. One run, no other
engine measured on this model.

### Parallel requests on the Tesla T4 (Qwen2.5-0.5B FP16, build of commit 2aa005e)

Aggregate generated tokens/s with N simultaneous requests of 150 tokens each (best of two passes, `--max-seqs 32`, speculation off, vLLM 0.34.0 with
prefix caching off, same Colab T4 session, one run each):

| parallel requests | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| vLLM 0.34.0 | 174 | 682 | 1231 | 2113 | 3371 |
| fLLM | 186 | 642 | 1256 | 2277 | 3679 |

fLLM is 7 % ahead with one request and 2 to 9 % ahead from 8 requests on, and 6 % behind with 4. This is parity-plus, not a large lead. The last change was
to stop splitting the columns of the tensor-core GEMV on Turing (about 5 % at 8 requests). At 8 requests the GPU is busy 90 % of the time and the dense
GEMV reaches about 70 % of the card's bandwidth, so the remaining room is in that kernel, not in scheduling.

Follow-up on the same T4: the tensor-core GEMV for up to 8 tokens now uses 16 warps per block on Turing (`FLLM_CUDA_SKINNY_WARPS`, 8 elsewhere). Aggregate tokens/s
with 1 / 4 / 8 / 16 / 32 requests: 16 warps 180 / 651 / 1285 / 2404 / 3719, 8 warps 180 to 183 / 629 to 636 / 1231 to 1237 / 2309 to 2354 / 3683 to 3736; 4 warps
and 2 warps are slower (8 requests: 1159 and 1044). Against vLLM (174 / 682 / 1231 / 2113 / 3371): 4 % ahead at 8 requests, 14 % at 16, 10 % at 32, 5 % behind at 4. T4 runs vary by
about 2 % from session to session.

Second follow-up (new T4 session, 16 warps, slabs in flight per warp `FLLM_CUDA_SKINNY_UF`, two runs each): 1 slab 681 / 673 tokens/s with 4 requests and 1330 / 1303 with 8,
2 slabs 665 / 659 and 1302 / 1293, 4 slabs 660 / 651 and 1292 / 1262. One slab in flight is now the default on Turing; the 4-request gap to vLLM (682) is closed
(the session itself is about 3 % faster than the earlier one, so only comparisons inside this table are meaningful). A100 and newer keep four slabs.

### fLLM against vLLM over quantization, users and context length (Tesla T4, 2026-11-28)

Same Colab T4 session for every cell, Qwen2.5-1.5B-Instruct (dense) and granite-3.0-1b-a400m-instruct (MoE), vLLM 0.34.0 (`--dtype float16`, prefix
caching off, `--max-num-seqs 32`), fLLM `--max-seqs 32` with speculation off. Each cell: N parallel requests, each with a prompt of about `ctx` tokens and 96
generated tokens, best of two runs, **total tokens per second (prompt + generated) of the whole batch**, fLLM / vLLM. The 4-bit weights are different
formats (fLLM Q4_K_M re-encoded from the FP16 checkpoint; vLLM AWQ and GPTQ-Int4 checkpoints), the 8-bit weights too (Q8_0 against GPTQ-Int8): the comparison
is by size class, not by identical numbers. Contexts of 3000 tokens with 32 users were not run (96k tokens of prompt).

| model, quantization | ctx 32, 1 user | 4 | 16 | 32 | ctx 1024, 1 | 4 | 16 | 32 | ctx 3000, 1 | 4 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dense FP16 | 105 / 95 | 379 / 365 | 1097 / 1244 | 1941 / 1850 | 771 / 617 | 2142 / 1524 | 3875 / 2461 | 4631 / 2683 | 1633 / 859 | 3370 / 1268 | 4551 / 1453 |
| Dense 8 bit (Q8_0 / GPTQ-Int8) | 161 / 147 | 493 / 562 | 1292 / 1742 | **373** / 2477 | 1011 / 839 | 1971 / 1779 | 2877 / 2437 | **1707** / 2511 | 1718 / 962 | 2496 / 1264 | 3089 / 1404 |
| Dense 4 bit (Q4_K_M / AWQ) | 206 / 190 | 610 / 719 | 1612 / 2124 | 2226 / 2882 | 1399 / 1009 | 2545 / 2044 | 3600 / 2754 | 3795 / 2760 | 2281 / 1074 | 3203 / 1336 | 3734 / 1460 |
| Dense 4 bit (Q4_K_M / GPTQ-Int4) | 206 / 183 | 610 / 699 | 1612 / 2079 | 2226 / 2805 | 1399 / 1004 | 2545 / 2020 | 3600 / 2618 | 3795 / 2686 | 2281 / 1070 | 3203 / 1346 | 3734 / 1454 |
| MoE FP16 | 177 / 15 | 532 / 30 | 1501 / 83 | 1961 / 99 | not run for vLLM | | | | | | |

What the table says:

- **Long prompts: fLLM is ahead in every quantization.** With 3000 tokens of context 1.9 to 3.1 times (FP16), 1.8 to 2.2 times (8 bit) and 2.1 to 2.6 times
  (4 bit) the total throughput of vLLM; with 1024 tokens 1.25 to 1.7 times (FP16), 1.1 to 1.2 times (8 bit, up to 16 users) and 1.25 to 1.4 times (4 bit).
- **One user: fLLM is ahead by 8 to 14 % in every quantization**, also with a short prompt.
- **Short prompts with 4 to 32 users on quantized weights: fLLM is behind vLLM by 12 to 26 %** (4 bit: 4 users -15 %, 16 users -24 %, 32 users -23 %; 8 bit: -12 %
  and -26 % up to 16 users). This is the decode of 4 to 32 simultaneous sequences with the Marlin / AWQ kernels of vLLM against the dequantizing GEMMs of fLLM
  (mmvq up to 16 tokens, qgemm above): not closed. With FP16 weights the two are level (+4 % to -12 %).
- **The 8-bit cliff at 32 users was a bug, fixed in this session:** the Q8_0 GEMM for 17 to 32 tokens needed 67584 bytes of shared memory, Turing has 65536, so
  the call declined and the projection ran in the generic FP32 kernel (32 users: 373 tokens/s against 1292 with 16). It now falls back to two 16-token tiles
  (commit `bfa5478`): 32 users with a short prompt 373 -> 1465 tokens/s, with 1024 tokens of context 1707 -> 3152 (vLLM 2477 and 2511). Still behind vLLM
  with short prompts (-41 %), ahead with a 1024-token context (+25 %).
- **MoE (granite-3.0-1b-a400m, FP16):** vLLM 0.34.0 runs this model at 15 to 99 tokens/s on this GPU, a slow fallback path of that version and not its best,
  so the ratio (12 to 21 times) says little about a tuned vLLM; fLLM with Q8_0 experts is 1.3 to 2 times faster again than its FP16 (365 / 789 / 1681 / 1513
  tokens/s with 1 / 4 / 16 / 32 users, short prompt).
- Not measured: other models and sizes, contexts between 1k and 3k, real chat templates, A100 and newer GPUs.

Two things tried for the short-prompt, 4 to 32 users gap on quantized weights (T4, Qwen2.5-1.5B, total tokens per second with 2 / 4 / 8 / 16 / 32 users, short prompt),
both without gain and not kept:

| variant | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Q4_K_M, default (`FLLM_CUDA_MMVQ_MAXB=4`) | 413 | 599 | 938 | 1658 | 2315 |
| Q4_K_M, integer-dot kernel up to 8 tokens | 331 | 599 | 859 | 1554 | 2279 |
| Q4_K_M, integer-dot kernel up to 16 tokens | 411 | 647 | 810 | 1032 | 2252 |
| Q4_K_M, asynchronous decode scheduling also for the quantized embedding (F16 copy on the device, 445 MiB) | 332 | 602 | 954 | 1576 | 2239 |
| Q8_0, default | 299 | 493 | 730 | 1284 | 1418 |
| Q8_0, asynchronous decode scheduling with the F16 embedding copy | 300 | 489 | 727 | 1279 | 1440 |

The decode of 4 to 32 sequences on quantized weights is limited by the GPU kernels, not by the host: the remaining gap to vLLM's Marlin / AWQ kernels needs a
kernel-level change, not a scheduling one.

GPU profile of the quantized decode at 4 users (Tesla T4, Qwen2.5-1.5B Q4_K_M, `FLLM_CUDA_PROFILE=1`, CUDA graphs off): the Q4_K projections of 1 to 4 tokens take
0.032 ms per call on average (128k calls, 4.1 s in total, 997 GMAC/s, about 140 GB/s of weights, 56 % of the roughly 250 GB/s the card reaches) and the Q6_K ones
0.047 ms (594 GMAC/s, about 120 GB/s). The projections of this 1.5B model are small (hidden size 1536), so each call is closer to its launch and ramp-up latency
than to the memory bandwidth: the lever is fewer and fatter launches (fusing neighbouring projections) or a faster small-batch kernel, not the scheduling.
Not built; the numbers above are the baseline for it.

Also without gain (same T4, same model, short prompt, total tokens per second with 2 / 4 / 8 / 16 / 32 users): FP16 activations for the quantized models
(`FLLM_ACT_DTYPE=f16`; the merged q/k/v and gate/up matrices of `FLLM_MERGE_PROJ` need Marlin 4-bit weights, which the K-quants are not): Q4_K_M 404 / 632 / 921 /
1479 / 2164 against 413 / 599 / 938 / 1658 / 2315 with FP32 activations, Q8_0 291 / 478 / 716 / 1278 / 1383 against 299 / 493 / 730 / 1284 / 1418. Merging the projections
of a Q4_K_M model would also fail on the weight types, which differ between q, k and v (attn_v is Q6_K in Q4_K_M). The only open way to close the 12 to 26 %
is a faster small-batch kernel for the K-quants (or a grouped launch that takes different weight types), not built.

Q8_0 with 32 users, short prompt (T4, Qwen2.5-1.5B, 2 / 4 / 8 / 16 / 32 users, total tokens per second): a 32-row, 32-token tile that reads the weights once
instead of two 16-token tiles gave 284 / 477 / 712 / 1221 / 1373 against 299 / 493 / 730 / 1284 / 1418, so the 17 to 32 token step on 8-bit weights is not limited by
re-reading the weights (a step takes about 32 ms, slower than the FP16 model's at the same batch size: the dequantizing tensor-core GEMM is limited by its own
conversion work on Turing). Not kept.

Q8_0 prompts of 16 or more tokens on the int8 tensor cores (`FLLM_INT8_GEMM=1`, `int8_gemm.cu`), T4, Qwen2.5-1.5B, short prompt, total tokens per second with 2 / 4 / 8 / 16 / 32
users: 292 / 483 / 699 / 882 / 1129 against 299 / 493 / 730 / 1284 / 1418 with the default kernels; the generated text is correct, the path is slower on Turing and
stays off.

A dp4a kernel for Q8_0 with 5 to 32 tokens (activations of a 256-column chunk staged in shared memory, 16 tokens per pass over the weights) measured on the T4
(Qwen2.5-1.5B, short prompt, total tokens per second with 2 / 4 / 8 / 16 / 32 users): 301 / 502 / 749 / 969 / 977 against 295 / 496 / 731 / 1300 / 1446 with the
tensor-core GEMM it would replace. It is slower from 16 users on, and because it quantizes the activations to int8 the generated text differs from the FP16-activation
GEMM in a third of the requests of a batch (24 greedy tokens), so it was reverted. The estimate that made it look promising (about 7 ms per pass from bandwidth and
issue rate) did not hold: the shared-memory staging with a barrier per 256 columns and the register pressure of 16 tokens x 2 rows per lane cost more than the
re-read of the weights they save.

Kernel-level findings for the quantized small-batch decode (Tesla T4, `scripts/cuda_microbench`, Nsight Systems and Nsight Compute on the Q4_K_M 1.5B model):

- Share of the GPU time with 4 users: `mmvq_q4k_kernel` 58.7 % (31 us per call), `mmvq_q6k_kernel` 13.1 %, attention 6.9 %, the generic FP32 `gemm_kernel` 6.1 %
  (336 calls of 460 us in some layers); with 16 users `qgemm4k_sb_kernel` 53 % (44 us per call), `qgemm6k_sb_kernel` 13 %.
- Bandwidth ceiling of this card for the same 7.7 MB of weights (gate / up / down projection): a pure streaming read reaches 248 to 265 GB/s (30 us). The
  dp4a kernel (`mmvq`) takes 47 / 64 / 69 / 83 us with 1 / 2 / 3 / 4 tokens: it is instruction-bound from the second token on (time grows with every token). The
  tensor-core kernel takes 114 us with 5 to 16 tokens almost independent of the batch size: 30 % of the ceiling.
- Nsight Compute on `qgemm4k_sb_kernel<64, 16, 4, 1, 2>` (8960 x 1536, 16 tokens): occupancy 12.5 % (4 warps per SM, one per scheduler: 34.8 KB of shared memory per block
  allows one block), a scheduler issues every 3.5 cycles (28 % of the cycles), stalls 29 % long scoreboard, 20 % fixed-latency dependency, 7 % barrier; DRAM 31 %,
  compute 24.5 %: latency-bound with about 8 instructions per weight (about twice the dequantization needs). A tail of 3.5 waves wastes up to 25 %.
- More stages (3) and smaller tiles (32 rows, 2 warps) are slower (more activation traffic per weight, same occupancy); 128 rows with 8 warps is 10 to 20 % faster for
  5 to 8 tokens and for the small projections (1536 x 1536: 12.3 -> 9.6 us), equal for the big ones at 16 tokens, 17 % slower for k / v (256 rows): used on Turing for
  rows >= 1024 (commit after `d749c0d`).
- What would close the rest is a restructured kernel (more warps per SM at the same shared memory, about half the instructions per weight), not a parameter.

End to end effect of the 128-row, 8-warp Q4_K tile on Turing (same T4 session, Qwen2.5-1.5B Q4_K_M, short prompt, total tokens per second with 2 / 4 / 6 / 8 / 12 / 16 / 32
users): before 407 / 632 / 666 / 922 / 1178 / 1512 / 2269, after 405 / 640 / 690 / 961 / 1215 / 1609 / 2313 (+4 %, +3 %, +6 %, +2 % from 6 to 32 users; 2 and 4 users
run the dp4a kernel and are unchanged). A small gain, not the 2x that the bandwidth ceiling would allow.

Same micro-benchmark (Tesla T4, shapes of Qwen2.5-1.5B, 5 to 32 tokens) for the Q8_0 and Q6_K GEMM kernels (`scripts/cuda_microbench/bench_q8.cu`, `bench_q6k.cu`; results are
checksummed, all tile shapes of a kernel give the same result bit for bit):

- Q8_0, 14.6 MB gate / up projection: 123 / 124 / 129 us with 5 / 8 / 16 tokens (113 to 119 GB/s, about 45 % of the 250 GB/s ceiling), 204 / 207 us with 24 / 32 tokens
  (two 16-token passes, because the 32-token tile of `fllm_qgemm8_try` needs 67 KB of shared memory and declines on Turing; a 128-row non-staged tile takes the same time).
  The tile now used is the fastest of the ones that fit (32 rows: +42 %, 128 rows with 8 warps: +78 %, 128 rows with 4 warps: +143 %).
- Q6_K, 12 MB gate / up projection: 161 to 168 us with 5 to 16 tokens (about 73 GB/s, 30 % of the ceiling), 211 us with 24 / 32 tokens; the 128-row tiles do not fit into
  the 64 KB (they decline). Nothing to gain from a different tile there, the kernel needs the same restructuring as the Q4_K one (more warps per SM at the same shared memory,
  fewer instructions per weight).
- Variant 2 of the Q4_K kernel (`QG_VARIANT=2`, half2 scale arithmetic) is bit-identical to variant 0 in all 64 shape / batch / tile combinations and 10 % faster for the
  large projections (95 -> 84 us): now the default (commit `5283bfe`).

### T4: what limits the int8-mma small-batch Q4_K kernel (qmma_small.cu, gate 8960x1536, batch 5)
Debug switches remove one part of the work (results are wrong on purpose, timing only): full 67 us (115 GB/s); no activation loads 48 us; no mma 57 us; no scale update 50 us;
all three removed 47 us (163 GB/s). So even with zero compute the weight-load pattern (8 rows x 4 lanes, 8-byte loads, plus the split-K reduce kernel) stops at ~160 GB/s;
the compute parts add ~20 us on top because they are not overlapped with the loads. The way to the bandwidth limit is a better weight stream (16-byte row-contiguous loads staged
through registers/smem, fused split-K reduction), not faster arithmetic.

### T4: fllm_mmvq_try with the int8-mma Q4_K kernel against the FP16 GEMM it replaces (bench_try.cu, quantization of the activations included)
Qwen2.5-1.5B shapes, us per call, new path / qgemm4k: gate 8960x1536 batch 5: 69.9 / 86.9, batch 8: 73.5 / 90.1, batch 12: 97.8 / 106.9, batch 16: 101.8 / 108.4;
down 1536x8960 batch 8: 78.6 / 94.5; 1536x1536 batch 8: 21.3 / 21.9 but batch 12-16: 33 / 22 (slower). Results agree with the dp4a kernels to 1e-6 (relative to the rms).
So the new kernel takes 5..8 tokens (-18 %) and Q4_K 9..16 tokens stay on qgemm4k. Includes the ~10 us quantization kernel, which a fused norm+quant would remove.

### T4: the int8-mma Q4_K path inside the engine (rejected, opt-in with FLLM_CUDA_QS=1)
Qwen2.5-1.5B Q4_K_M, 128 new tokens per request, unique prompts, median of 6 runs, aggregate tok/s, control (path off) / candidate (path on) / control:
4 users 415 / 417 / -, 6 users 498 / 329, 8 users 647 / 413 (second control run did not finish: the candidate run left the server with 500 "generation controls leave no valid next token"
errors in the warm-up, i.e. wrong logits in at least one configuration (CUDA graph with 2 rows recorded)). The micro-benchmark gain (-18 % per call at 5..8 tokens) does not carry over:
in the engine the activations are quantized by a separate kernel and the fused norm / GLU quantization paths now see batch 5..8, which costs more than the kernel saves.
Default is therefore back to the FP16 GEMM (qgemm4k.cu); the kernel stays behind FLLM_CUDA_QS=1 until the fused quantization and the wrong result are understood.
Lesson (inference-optimisation skill): a micro-benchmark win has to be confirmed end to end with controls before it becomes a default.

### T4, 16 users, Q4_K_M: where the short-prompt gap to vLLM comes from (nsys, 12 s of steady load, commit 7d5d846)
GPU time by kernel: generic FP32 `gemm_kernel<Q4_K>` 48.9 % (6048 launches, 545 us on average), `qgemm4k_sb` 21 %, generic `gemm_kernel<Q6_K>` 13 %, `qgemm6k_sb` 10 %, attention 2 %.
The same projection shapes ran in `qgemm4k_sb` (24 rows-blocks: 41 us) and in the generic kernel (451 us) in the same trace: 19 % of the Q4_K calls were declined by the tensor-core GEMM.
Cause: for 33..64 tokens (prefill of new users mixed into the step) the 64-token tile needs 2 * (64*144 + 64*512) = 83968 bytes of shared memory, Turing has 65536, so
`launch_sb` returned 0 and `fllm_cuda_linear` fell through to the generic FP32 kernel; the same in qgemm6k (96 KB), qgemm5k and, for the 128 x 64 tile, qgemm8.
Fix (commit a7d386b): two tiles of at most 32 tokens when the 64-token tile does not fit. Measured next.

### T4: 33..64-token GEMM tiles on Turing, end to end (commit a7d386b, Qwen2.5-1.5B Q4_K_M)
nsys at 16 users after the fix: no generic FP32 `gemm_kernel` left (it was 62 % of the GPU time), 7364 decode steps in the same 12 s window against 5320 before (+38 %).
Staggered load (N workers, each sends the next request as soon as the last answered; 96 generated tokens, prompts of about 20 tokens; total tokens per second
= prompt + generated, median of 3 windows of 15 s; old / new / old, old with `FLLM_CUDA_NO_QS=1`; same server flags, `--max-seqs 32`):

| users | old (1st) | new | old (2nd) | new vs mean of old |
|---|---|---|---|---|
| 4 | 974 | 951 | 1002 | -4 % (noise) |
| 8 | 1109 | 1416 | 1086 | +29 % |
| 16 | 1439 | 2250 | 1515 | +52 % |
| 32 | 2040 | 2985 | 2209 | +40 % |

For orientation only (other harness, 32-token prompts, vLLM 0.34.0 AWQ, same GPU, earlier today): 4 users 719, 16 users 2124, 32 users 2882. fLLM is now above those numbers at 16 and 32 users with a
similar load shape, but the two clients are not the same, so this is not a verdict; the same-harness comparison with vLLM is still to be run. The simultaneous-start run (all users start together, no
33..64-token steps) showed no difference (606 / 629 / 581 at 16 users), as expected. At 4 users, nothing changed; the gap there (decode of 4 tokens, mmvq) is open.

### T4, same client, same session: fLLM Q4_K_M against vLLM 0.34.0 AWQ (Qwen2.5-1.5B-Instruct, short prompts, staggered load)
Client: N workers, each sends the next request when the last was answered, 96 generated tokens, prompts of about 20 tokens, total tokens per second (prompt + generated), median of 3
windows of 15 s after a warm-up. fLLM commit a7d386b (`--max-seqs 32`, 4096 context), vLLM `--dtype float16 --max-num-seqs 32 --max-model-len 4096 --gpu-memory-utilization 0.8`.
The weight formats differ (Q4_K_M re-encoded 4.8 bits against AWQ 4 bit with FP16 activations): same size class, not the same numbers.

| users | vLLM AWQ | fLLM Q4_K_M | fLLM / vLLM |
|---|---|---|---|
| 4 | 755 | 951 | 1.26 |
| 8 | 1293 | 1416 | 1.10 |
| 16 | 2030 | 2250 | 1.11 |
| 32 | 2292 | 2985 | 1.30 |

Not measured with this client: other quantizations, long contexts, MoE, other GPUs.

### T4, same client: fLLM Q8_0 (Qwen2.5-1.5B-Instruct, short prompts, staggered load, commit a7d386b)
Total tokens per second at 4 / 8 / 16 / 32 users: 586 / 863 / 1440 / 1548 (median of 3 windows of 15 s). The vLLM GPTQ-Int8 run and the long-context runs of this
session were lost when the Colab runtime expired before the results were copied; they are re-run.

### T4, same client, long prompts (about 900 tokens of random words per request, unique, 96 generated tokens): fLLM (commit a7d386b)
Total tokens per second (prompt + generated), 4 / 16 users: Q4_K_M 3863 / 3861, Q8_0 2247 / 2897. The vLLM numbers for the same load follow.

### T4, same client: fLLM Q8_0 against vLLM 0.34.0 GPTQ-Int8 (short prompts, staggered load, total tokens per second)
| users | vLLM GPTQ-Int8 | fLLM Q8_0 | fLLM / vLLM |
|---|---|---|---|
| 4 | 610 | 586 | 0.96 |
| 8 | 1072 | 863 | 0.80 |
| 16 | 1732 | 1440 | 0.83 |
| 32 | 2310 | 1548 | 0.67 |

**fLLM is behind on 8-bit weights with short prompts**, by 4 % (4 users) to 33 % (32 users). Q4_K_M is ahead (see above), so the next target is the Q8_0 path for 5..32 tokens.

### T4, same client, long prompts (about 900 tokens of random words per request, unique): fLLM against vLLM 0.34.0, total tokens per second (4 / 16 users)
| weights | vLLM | fLLM | fLLM / vLLM |
|---|---|---|---|
| 4 bit (AWQ / Q4_K_M) | 3052 / 3428 | 3863 / 3861 | 1.27 / 1.13 |
| 8 bit (GPTQ-Int8 / Q8_0) | 1725 / 2629 | 2247 / 2897 | 1.30 / 1.10 |

With long prompts fLLM is ahead for both quantizations. With short prompts it is ahead at 4 bit and behind at 8 bit (previous tables).

### T4, 16 users, Q8_0 (Qwen2.5-1.5B), nsys, steady staggered load
GPU time by kernel: `qgemm8_sb<64,16,4,1,2>` 69.8 % (21690 launches, 113 us on average, up to 1.9 ms for the output head), `qgemm8<128,64,4,1,3>` (prompt steps of 33..64 tokens) 19.9 %,
attention 2.9 %, split-K reduction 2.5 %, everything else under 1.5 % each; no generic FP32 `gemm_kernel` left. The weights are already converted with the 0x6400 magic-number trick
(qgemm8.cu), so the remaining gap to vLLM's GPTQ-Int8 at 8 to 32 users with short prompts (0.80 / 0.83 / 0.67) is the structure of the tile kernel on Turing (64 KB shared memory,
4 warps per SM), not an instruction-level detail; earlier tries (32-row tile, dp4a kernel, int8 tensor-core GEMM, FP16 activations) are listed above and did not help.

### Correction: what the earlier fLLM-against-vLLM tables do and do not show
The tables above that put fLLM Q4_K_M against vLLM AWQ and fLLM Q8_0 against vLLM GPTQ-Int8 compare **different weight formats** (different bits per weight, different
kernels, different rounding): they say how the two engines perform at about the same model size, **not** whether fLLM is faster for the same weights. A claim of "faster than vLLM in
a quantization" needs the same format on both sides: the same GGUF file (vLLM loads GGUF) or the same AWQ / GPTQ checkpoint (fLLM imports them). The next section does that.

### T4, same weights on both sides (partial, written while the runs are still going; the vLLM side follows)
Same client as above (short prompts, staggered load, total tokens per second at 4 / 8 / 16 / 32 users, commit a7d386b), fLLM:
- AWQ checkpoint `Qwen/Qwen2.5-1.5B-Instruct-AWQ` loaded directly: 897 / 1419 / 2150 / 2829
- GPTQ-Int8 checkpoint `Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8` loaded directly: 410 / 748 / 1131 / 1827
- GGUF Q4_K_M: 1025 / 1428 / 2325 / 3044

Same AWQ checkpoint (`Qwen/Qwen2.5-1.5B-Instruct-AWQ`), same session, same client: vLLM 0.34.0 757 / 1359 / 2056 / 2479 against fLLM 897 / 1419 / 2150 / 2829 at 4 / 8 / 16 / 32 users:
fLLM / vLLM = 1.18 / 1.04 / 1.05 / 1.14. fLLM GGUF Q8_0 in the same session: 568 / 846 / 1416 / 1508.

Same GPTQ-Int8 checkpoint (`Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8`), same session, same client: vLLM 592 / 1099 / 1744 / 2291 against fLLM 410 / 748 / 1131 / 1827 at 4 / 8 / 16 / 32 users:
fLLM / vLLM = 0.69 / 0.68 / 0.65 / 0.80. **With identical GPTQ-Int8 weights fLLM is 20 to 35 % slower.** (The fLLM path for this checkpoint is the generic one for GPTQ weights, not the
tuned Q8_0 kernels.)

vLLM 0.34.0 cannot load the GGUF files used for the fLLM Q4_K_M / Q8_0 runs: `--load-format gguf` is rejected ("Load format `gguf` is not supported") and a local `.gguf` path
is treated as a repository id. So **for GGUF quantizations there is no identical-weights comparison with vLLM**; the identical-weights comparisons that exist are AWQ (fLLM ahead by
4 to 18 %), GPTQ-Int8 (fLLM behind by 20 to 35 %) and FP16 (earlier table, level). The earlier fLLM-Q4_K_M-against-AWQ and fLLM-Q8_0-against-GPTQ-Int8 tables are comparisons across formats.

### GPTQ 8-bit checkpoints are now kept as Q8_0 (converter, `rust/checkpoint`)
Cause of the GPTQ-Int8 gap measured above: the converter expanded AutoGPTQ 8-bit weights (`GptqBits`) to **F16** (twice the bytes, FP16 speed: 410 tokens/s at 4 users, the same as
the FP16 model), while the symmetric integer weights of `compressed-tensors` were already written as `Q8_0`. A GPTQ 8-bit tensor whose scales cover whole 32-input blocks, without
activation reordering and with `code - zero` inside a signed byte, now becomes `Q8_0` exactly (same values, f16 scale), at half the bytes and on the tuned Q8_0 kernels. Unit test:
`gptq_8_bit_is_written_as_q8_0_without_changing_a_value`. Measurement of the speed on a T4 follows with the next build.

### T4, identical checkpoints, new session (fLLM commit fb228a4, same client, 4 / 8 / 16 / 32 users, total tokens per second)
fLLM, GPTQ-Int4 checkpoint (`Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4`): 1011 / 1639 / 2443 / 3137.
fLLM, GPTQ-Int8 checkpoint with the converter of that commit (still expanded to F16, see the warning of the converter; control for the Q8_0 conversion): 425 / 783 / 1177 / 1926.
The vLLM side and the FP16 checkpoint follow.

vLLM 0.34.0, same session and client: GPTQ-Int8 622 / 1077 / 1780 / 2339, GPTQ-Int4 804 / 1413 / 2185 / 2620. fLLM / vLLM:
- GPTQ-Int4 (same checkpoint): 1011 / 1639 / 2443 / 3137 against 804 / 1413 / 2185 / 2620 = 1.26 / 1.16 / 1.12 / 1.20 (fLLM ahead).
- GPTQ-Int8 (same checkpoint, fLLM still expanding it to F16): 425 / 783 / 1177 / 1926 against 622 / 1077 / 1780 / 2339 = 0.68 / 0.73 / 0.66 / 0.82 (fLLM behind).

FP16 checkpoint (`Qwen/Qwen2.5-1.5B-Instruct`, same session and client): fLLM 408 / 700 / 1105 / 2000 against vLLM 466 / 887 / 1492 / 2233: fLLM / vLLM = 0.88 / 0.79 / 0.74 / 0.90.
**With FP16 weights fLLM is behind in this load (short prompts, staggered arrivals)**; the older FP16 table above (all users start together, 96 generated tokens) was level, so
the difference is the load shape: new requests arriving while others decode (mixed prompt and decode steps) are slower in fLLM.

GPTQ-Int8 checkpoint with the converter that keeps it as Q8_0 (commit 8c94149), fLLM, same session and client: 512 / 751 / 1385 / 1629 (before, expanded to F16: 425 / 783 / 1177 / 1926).
vLLM on the same checkpoint: 622 / 1077 / 1780 / 2339. fLLM / vLLM = 0.82 / 0.70 / 0.78 / 0.70. The Q8_0 form helps at 4 and 16 users (+20 %, +18 %) and does not at 8 and 32
(-4 %, -15 %: in the F16 form those steps run the FP16 tensor-core GEMM, which is better at 32 tokens than the Q8_0 tile kernel). **For 8-bit weights fLLM stays 18 to 30 % behind vLLM
on this load**; the 8-bit tile kernel on Turing (4 warps per SM, dequantization in the loop) remains the open item.

Summary of the identical-weights comparisons on the T4 (Qwen2.5-1.5B, short prompts, staggered load, 4 / 8 / 16 / 32 users), fLLM / vLLM:

| weights | 4 | 8 | 16 | 32 |
|---|---|---|---|---|
| AWQ (4 bit) | 1.18 | 1.04 | 1.05 | 1.14 |
| GPTQ-Int4 | 1.26 | 1.16 | 1.12 | 1.20 |
| GPTQ-Int8 (Q8_0 form) | 0.82 | 0.70 | 0.78 | 0.70 |
| FP16 | 0.88 | 0.79 | 0.74 | 0.90 |

### Decision: no conversion of checkpoint formats
The GPTQ-Int8 to Q8_0 conversion of the converter (commits fb228a4, 8c94149) is reverted: every quantization has to run natively in its own format, not be re-encoded into another one. The GPTQ-Int8 numbers above that
use the Q8_0 form (512 / 751 / 1385 / 1629) therefore do not describe a path that is kept. What remains to be done is a native kernel for the GPTQ 8-bit layout (`qweight` int32 `[in / 4, out]`, `qzeros`, `scales`,
`g_idx`) and FP16 / BF16 paths that are faster than vLLM's in the mixed prompt and decode steps.

### GPTQ-Int8 native: Q8Z + vLLM's 8-bit Marlin GEMM (commit 370bb75, T4, Qwen2.5-1.5B-Instruct-GPTQ-Int8, same client)
No conversion of the weights' values: the 8-bit codes, the f16 group scales and the zero points are kept (`Q8Z128` rows) and multiplied by the 8-bit Marlin kernel (uint8b128), the one vLLM runs for this checkpoint.
Checked: greedy answers are correct ("The capital of France is Paris.", "17 x 23 = 391"), no request failed. Total tokens per second at 4 / 8 / 16 / 32 users: **587 / 1015 / 1761 / 2633**
(before: F16-expanded 425 / 783 / 1177 / 1926). vLLM on the same checkpoint in two earlier sessions: 592-622 / 1077-1099 / 1744-1780 / 2291-2339. fLLM / vLLM = about 0.94 / 0.94 / 0.99 / 1.13:
level at 16 users, ahead at 32, 6 % behind at 4 and 8. This first version loses the GLU fusion and the residual accumulation that the 4-bit Marlin path has; the load of the checkpoint was slow (column-wise
reads) and is fixed in the next commit.

Same session, same GPU and client, identical checkpoint (`Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8`; fLLM commit 01e44ee, 8-bit Marlin without the GLU / residual fusions): fLLM native **591 / 1042 / 1721 / 2617**,
vLLM 0.34.0 **603 / 1062 / 1725 / 2336** at 4 / 8 / 16 / 32 users, no failed requests; the greedy answers of both engines are word for word the same. fLLM / vLLM = 0.98 / 0.98 / 1.00 / 1.12.
That is level with vLLM at 4 to 16 users and 12 % ahead at 32. The next commit (fac3607) runs 8-bit weights through the 4-bit entry points, which brings the GLU fusion, the fused residual add / norm and the shared FP16 activations to them.

With the fusions (commit fac3607: 8-bit weights through the 4-bit Marlin entry points), same session: **599 / 1047 / 1774 / 2630** against vLLM 603 / 1062 / 1725 / 2336 at 4 / 8 / 16 / 32 users:
fLLM / vLLM = 0.99 / 0.99 / 1.03 / 1.13. At 4 and 8 users the two are level; the 4-bit weights have a small-M GEMV of their own for 1 to 4 rows (`fllm_marlin_gemv.cu`) that the 8-bit kernel does not have yet.

With the 8-bit small-M GEMV (commit cedde74), a new session, identical checkpoint, same client, fLLM then vLLM one after the other: fLLM **618 / 1057 / 1822 / 2678**, vLLM 0.34.0 **597 / 1108 / 1737 / 2317** at 4 / 8 / 16 / 32 users,
no failed requests, same greedy answers. fLLM / vLLM = 1.04 / 0.95 / 1.05 / 1.16. Across the sessions of this work vLLM measured 592-622 / 1062-1108 / 1725-1780 / 2291-2339 on this checkpoint, so the 8-user cell
is the only one where fLLM stays behind (0.95 to 0.99): ahead at 4, 16 and 32 users, 1 to 5 % behind at 8.

### FP16 (Qwen2.5-1.5B-Instruct), same session, same client, staggered load: fLLM against vLLM 0.34.0 (commit 3252001 binary)
Total tokens per second at 4 / 16 / 32 users: fLLM **405 / 1112 / 1917**, vLLM **442 / 1444 / 2028**; fLLM / vLLM = 0.92 / 0.77 / 0.95. `nvidia-smi` utilization was 95 to 100 % for both, so the gap is in
the GPU work, not idle time. nsys at 16 users (12 s window of the fLLM server, FP16 weights): the projections run in cuBLASLt's `turing_s1688gemm_fp16_256x64_sliced1x2` (35 % of the kernel time, 153 us for the 8960 x 1536
gate / up projections of 27.5 MB, 180 GB/s = 72 % of the card), `128x64` 22 %, `64x64` 9 %, the sampler `sample_rows_kernel` 10 % (273 us per call), attention 4 %. With 16 users arriving one after
the other most steps are mixed (16 decode rows plus the tokens of a new prompt, 17 to 60 rows), which is the range where fLLM leaves the FP16 tensor-core GEMV (<= 16 rows) for cuBLASLt. Open: a GEMM for 17 to 64 rows that
reads the 16-bit weights at the bandwidth limit, and a cheaper sampler (273 us per step is 10 % of the GPU time at 16 users).

### T4 A/B (`FLLM_CUDA_SKINNY_MAXB=32/64`, Turing `9..16` threshold, mixed-step device sampling and CUDA sampler; same session)

**`FLLM_CUDA_SKINNY_MAXB=32` / `64` rejected on Turing (commit `0b476eb`, `Qwen/Qwen2.5-1.5B-Instruct` FP16, ABCA order, greedy outputs verified identical):** at `32` concurrent users (`sync`, `temp=0`), `dense_skinny_kernel` with 16-row tiles fell behind `cuBLASLt`: default (`cuBLASLt`, max 16) **3990 / 3780** total tok/s vs `MAXB=32` **2974** (-23%) and `MAXB=64` **3263** (-16%); staggered `32u` similarly dropped from **3286 / 3054** to **2617** (`MAXB=32`) and **3031** (`MAXB=64`). `FLLM_CUDA_SKINNY_MAXB` therefore stays `16` by default.

**Where `dense_skinny_kernel` actually crosses over against `cuBLASLt` on Turing (`sm_75`, pure decode `max_tokens=96`, `ignore_eos=True`, ABA order):** `4` users **532 / 526 vs 249** (`dense_skinny` +113%), `8` users **925 / 905 vs 268** (+242%), `12` users **1067 / 1047 vs 1134** (`cuBLASLt` **+7.3%**), `16` users **1367 / 1317 vs 1471** (`cuBLASLt` **+9.6%**). Routing `batch >= 9` on Turing (`fllm_cc() < 80`) to `cuBLASLt` in auto mode recovers that `9..16` gap while keeping `2..8` on `dense_skinny`.

**Mixed-step device sampling + CUDA sampler speedup:** in staggered `t=0.7` loads (`Qwen2.5-1.5B-Instruct`, `vocab=151936`, `generation_config.json` defaults `top_k=20, top_p=0.8, repetition_penalty=1.1`), any step with a finished prefill fell back to host sampling across all rows (`postprocess_ms` **6.68 ms/step** at `16u` and **16.01 ms/step** at `32u`), and `sample_rows_kernel` ran 32 global passes in `mass_threshold` with `kBlock=1024`. Keeping completed-prompt immediate-decode rows in the device sampler (`runtime.rs`) and compacting `top_k <= 512` survivors into shared memory with an 8-pass 4-bit radix `mass_threshold` and `kBlock=512` (`sampling.cu`) cut `selftest-gpu --device cuda --only sampling` `sample_rows filters` from **1.63 / 4.04 / 12.55 ms** to **0.43 / 1.17 / 3.78 ms** (`3.3x–3.9x` faster) and dropped `postprocess_ms` from **6.68 / 16.01 ms** to **0.03 / 0.05 ms**.

ABCA check in the same T4 session (`Qwen/Qwen2.5-1.5B-Instruct` FP16, prefix/output cache and speculation off, `max_tokens=96`; `new` = `c0dc3cc` measured twice around `0b476eb` and `vLLM 0.34.0`), total tokens/s (and mean TTFT):

| workload (`Qwen2.5-1.5B` FP16) | `fLLM 0b476eb` | `fLLM c0dc3cc` (run 1 / run 2) | `vLLM 0.34.0` | `fLLM new / vLLM` |
|---|---|---|---|---|
| `sync` `t=0`, `ignore_eos`, `16u` | 1381.7 (322 ms) | **1584.3 / 1570.7** (272 / 336 ms) | 1635.0 (345 ms) | 0.96x (+14% vs `0b476eb`) |
| `sync` `t=0`, `ignore_eos`, `32u` | 2338.6 (537 ms) | **2380.2 / 2332.3** (479 / 527 ms) | 2248.5 (551 ms) | **1.05x** |
| `staggered` `t=0.7`, `16u` | 950.5 (132 ms) | **1183.5 / 1148.5** (83 / 86 ms) | 1270.5 (86 ms) | 0.92x (+23% vs `0b476eb`) |
| `staggered` `t=0.7`, `32u` | 1288.2 (186 ms) | **1724.7 / 1661.1** (105 / 114 ms) | 2006.3 (128 ms) | 0.84x (+31% vs `0b476eb`) |
| `staggered` `t=0.7`, `ignore_eos`, `16u` | 960.1 (108 ms) | **1246.1 / 1231.4** (75 / 80 ms) | 1403.5 (80 ms) | 0.88x (+29% vs `0b476eb`) |
| `staggered` `t=0.7`, `ignore_eos`, `32u` | 1650.0 (195 ms) | **1972.3 / 2047.8** (128 / 117 ms) | 1961.9 (153 ms) | **1.02x** (+22% vs `0b476eb`) |

### T4 identical-weights Long-Context & MoE comparisons against vLLM 0.34.0 (same session)

Same T4 session, identical checkpoints converted with `--outtype preserve` (FP16, GPTQ-Int8 `Q8Z`, and `Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` as `Q4Z`), prefix caching off on both engines, `max_tokens=64`, `ignore_eos=True`, total tokens/s (and mean TTFT):

| model, quantization | `~835 tok` `1u` | `4u` | `16u` | `~2346 tok` `1u` | `4u` | `16u` |
|---|---|---|---|---|---|---|
| Dense `Qwen2.5-1.5B-Instruct` FP16 (`fLLM` / `vLLM`) | **832** / 669 (146 / 294 ms) | **2220** / 1711 (419 / 698 ms) | **3817** / 2646 (1327 / 2213 ms) | **1762** / 1010 (415 / 1244 ms) | **3532** / 1517 (1192 / 3429 ms) | **4547** / 1699 (3737 / 11032 ms) |
| Dense `Qwen2.5-1.5B-Instruct-GPTQ-Int8` (`Q8Z` / `vLLM`) | **1184** / 946 (171 / 312 ms) | **2544** / 2041 (498 / 744 ms) | **3958** / 2868 (1577 / 2260 ms) | **2186** / 1218 (494 / 1251 ms) | **3498** / 1616 (1435 / 3483 ms) | **4171** / 1727 (4457 / 11063 ms) |
| `Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` (`~118 tok`: `1 / 4 / 16u`, `~825 tok`: `1 / 4 / 16u`) | `~118`: **248** / 231 (62 / 87 ms) | `~118`: 562 / **596** (169 / 225 ms) | `~118`: **1538** / 1157 (509 / 591 ms) | `~825`: **913** / 691 (261 / 361 ms) | `~825`: **1632** / 1104 (713 / 1007 ms) | `~825`: **2295** / 1373 (2275 / 3111 ms) |

At long context with identical weights, fLLM leads vLLM 0.34.0 across every tested precision and concurrency: **1.24x–2.68x** on FP16 Dense, **1.25x–2.41x** on GPTQ-Int8 (`Q8Z` vs vLLM 8-bit Marlin), and **1.32x–1.67x** on `Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4` (4–16 users at ~825 tokens, and +33% at 16 users with ~118-token prompts). Note: on MoE with T4 16 GB VRAM, `--ctx 32768` initially spilled 11/24 layers to CPU due to 6.6 GB KV reservation; matching vLLM's `--max-model-len 6144` kept all 24/24 layers on GPU.

### T4 Uncached Out-of-the-Box Benchmarks (`perf/t4-marlin-q8-native`, commit `9bfb8c7`) vs `llama-server b12845`

Unique prompt prefixes per request (`0%` output-cache overlap; `wall_s ≈ lat_med_s`), default server settings (`F16` activations auto-enabled on CUDA `cc >= 75` for `Q8_0`/`Q8Z`, Turing `MarlinQ4K` minimum batch `49`, single-arena MoE expert packing + dynamic `moe_decode_max_rows`), total tokens/s:

| model / quantization | engine | `1u` | `4u` | `8u` | `16u` | `32u` |
|---|---|---|---|---|---|---|
| `Qwen2.5-1.5B` `Q4_K_M` short (`ptok=57..60`, `mt=100`) | `fLLM 9bfb8c7` / `llama-server` | **144.6** / 131.3 | **407.1** / 326.6 | **629.5** / 401.0 | **1094.9** / 680.8 | **1534.8** / 819.2 |
| `Qwen2.5-1.5B` `Q4_K_M` long (`ptok=1080`, `mt=64`) | `fLLM 9bfb8c7` / `c0dc3cc` / `llama-server` | **108.1** / 98.9 / 97.0 | **163.2** / 158.5 / 156.2 | **187.3** / 183.8 / 173.5 | **212.5** / 204.8 / 204.2 | — |
| `Qwen2.5-1.5B` `Q8_0` short (`ptok=58..61`, `mt=100`) | `fLLM 9bfb8c7` / `c0dc3cc` / `llama-server` | **123.9** / 116.5 / 97.7 | **410.3** / 343.7 / 283.9 | **776.3** / 513.6 / 390.6 | **1368.1** / 901.8 / 627.0 | **2029.8** / 984.2 / 788.2 |
| `Qwen2.5-1.5B` `FP16` short (`ptok=57`, `mt=100`) | `fLLM 9bfb8c7` | 66.8 | 237.2 | 397.4 | 721.4 | 1162.2 |
| `Qwen2.5-1.5B` `AWQ` short (`ptok=56`, `mt=100`) | `fLLM 9bfb8c7` | 178.9 | 586.1 | 1028.4 | 1701.6 | 2441.2 |
| `Qwen2.5-1.5B` `GPTQ-Int8 (Q8Z)` short (`ptok=57`, `mt=100`) | `fLLM 9bfb8c7` | 133.2 | 451.4 | 816.1 | 1447.8 | 2172.5 |
| `OLMoE-1B-7B` `Q4_K_M` short (`ptok=46..48`, `mt=100`) | `fLLM 9bfb8c7` / `llama-server` | 164.6 / **168.5** | **286.8** / 270.8 | **335.6** / 288.6 | 314.0 / **565.8** | 456.3 / **776.3** |
| `OLMoE-1B-7B` `Q4_K_M` long (`ptok=1171..1173`, `mt=64`) | `fLLM 9bfb8c7` / `llama-server` | 77.4 / **84.5** | 98.9 / **107.2** | 102.3 / **110.0** | 87.8 / **129.7** | — |

Key verified wins on T4:
- **`Q4_K_M`**: leads `llama-server b12845` across every concurrency (`1.10x–1.87x` short, `+4.1%–+11.4%` long).
- **`Q8_0` & `Q8Z`**: auto-enabling `F16` activations via CUDA capability (`supports_quant(0x8000_0018)`) boosted `Q8_0` **+6.4% to +106.2%** over `c0dc3cc` (**1.27x–2.58x** faster than `llama-server b12845`), with zero F32 fallback warnings.
- **`OLMoE-1B-7B` VRAM & `4u`/`8u`**: single contiguous CUDA arena packing (`48` vs `3,072` `cudaMalloc` allocations) fitted all `16/16` layers (`4.42 GB` weights, `7.68 GB` KV cache) without OOM, and dynamic `moe_decode_max_rows` (`8` for 64 experts / top-8) beat `llama-server` by **+5.9% (`4u`) / +16.3% (`8u`)**; multi-user MMQ MoE (`16u/32u` & long) remains open.

### T4 `OLMoE-1B-7B` Re-benchmark & `Inkling-2-Mini-UD-IQ3_XXS` + `DSpark Q8_0` (`main` commits `1d900f0` / `0004b3c`)

Fresh Tesla T4 (`15360 MiB`, `sm_75`), uncached unique prompts (`FLLM_PREFIX_CACHE=off`, `FLLM_OUTPUT_CACHE=off`), total tokens/s:

| model / quantization | engine | `1u` | `4u` | `8u` | `16u` | `32u` |
|---|---|---|---|---|---|---|
| `OLMoE-1B-7B` `Q4_K_M` short (`ptok=51`, `mt=100`) | `fLLM 1d900f0` / `llama-server b12845` | **189.1** / 162.0 | **305.4** / 270.6 | **345.8** / 328.0 | 446.6 / **698.2** | 714.6 / **828.9** |
| `OLMoE-1B-7B` `Q4_K_M` long (`ptok=1176`, `mt=64`) | `fLLM 1d900f0` / `llama-server b12845` | **88.9** / 87.5 | **109.5** / 108.4 | **114.7** / 108.5 | 123.0 / **131.0** | — |

- `OLMoE-1B-7B Q4_K_M`: `fLLM` now leads `llama-server b12845` in **6 of 9** cells (`+16.7%` short `1u`, `+12.9%` short `4u`, `+5.4%` short `8u`, `+1.6%` long `1u`, `+1.0%` long `4u`, `+5.7%` long `8u`) and improved `+40.1%–+56.6%` at `16u`/`32u` over `9bfb8c7`; setting `FLLM_CUDA_SKINNY_MAXB=32` reaches **522.7** tok/s at short `16u` (vs `487.9` default in a separate sweep) at the cost of `32u` (`624.5` vs `733.2`), while `llama-server` still leads at `16u`/`32u` (`698.2`/`828.9` short, `131.0` long).

Native Tesla T4 E2E verification of `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-IQ3_XXS.gguf`, `11.67 GB` weights, `0.40 GB` FP16 KV cache, `55.27 MB` scratchpad, `48/48` layers on GPU with zero CPU fallback, `--ctx 1024 --max-seqs 2 --max-batched-tokens 256`, `fLLM 0004b3c`):

| mode | EN (`ptok=34, mt=96`) | DE (`ptok=36, mt=96`) | speculative metrics (`/metrics`) |
|---|---|---|---|
| Standalone (`--speculative off`) | **15.49** tok/s (`6.197s`) | **15.36** tok/s (`6.249s`) | `fllm_spec_steps_total 0` |
| DSpark (`--speculative-model dspark-Inkling-2-Mini-Q8_0.gguf`, default adaptive `spec=7`) | 11.86 tok/s (`8.096s`) | 11.12 tok/s (`8.634s`) | `92` steps, `251` proposed / `104` accepted (`0.414` ratio), `2.13` tok/step |
| DSpark (`--num-speculative-tokens 2`) | 12.36 tok/s (`7.768s`) | 12.79 tok/s (`7.508s`) | `99` steps, `193` proposed / `97` accepted (`0.503` ratio), `1.98` tok/step |
| DSpark (`--num-speculative-tokens 4`) | 11.39 tok/s (`8.430s`) | 10.66 tok/s (`9.002s`) | `93` steps, `241` proposed / `103` accepted (`0.427` ratio), `2.11` tok/step |

- Key fixes enabling full native T4 execution of `Inkling-2-Mini-UD-IQ3_XXS` + `dspark-Inkling-2-Mini-Q8_0`:
  - `upload_moe_experts` (`cuda.rs`, `6de9bb5`): compute `dev_len` with `padded_blocks(cols)` for 32-value layouts (`Q8_0`, `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, `IQ4_NL`, `MXFP4`) when `cols` is not a multiple of 256 (e.g. `blk.20.ffn_down_exps.weight` `IQ4_NL` `cols=1152`).
  - `fllm_cuda_ink2_mix` (`api.cu`, `4726920`): forward `states_host` directly instead of staging a device pointer dereferenced on the CPU by `fllm_ink2_mix_launch`.
  - DSpark Markov context & unpadded `w2` (`dspine.rs`, `0004b3c`): allow `anchor_pos - 1` context lookup when the newly sampled anchor has not yet run through the target, and copy `base_row` before adding `markov_w2` (`200058` unpadded rows vs `201024` padded target vocab).
