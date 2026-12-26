# The output cache

A request whose answer is already determined — `temperature = 0`, one choice, no tools, no images — does not
have to be computed twice. Streamed and plain requests share the entries. The output cache keeps the answer and hands it out again, including a replay of the token stream
for streaming clients.

## What the key is

SHA-256 over everything that changes the text:

- the model and template identity (computed once at startup; a different model, a different chat template or a different
  architecture gives a different identity)
- the sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, the penalties, `max_tokens`, `seed`, `n`,
  `best_of`, `stop`)
- the grammar / `response_format`, when one is used
- the prompt **token ids** (not the text: the same text can tokenize differently)
- the tenant salt (see below)

Two requests share an entry only if they would have produced the same text. Anything non-deterministic is refused:
`temperature > 0`, `n > 1`, `best_of > 1`, logprobs, tools, images, `echo`, LoRA adapters (a separate adapter id would have
to be part of the key; until then those requests stay out).

## Configuration

| variable | default | meaning |
| --- | --- | --- |
| `FLLM_OUTPUT_CACHE` | `exact` | `exact` or `off` |
| `FLLM_OUTPUT_CACHE_BYTES` | `268435456` (256 MiB) | byte budget, LRU eviction |
| `FLLM_OUTPUT_CACHE_TTL` | `3600` | seconds an answer stays valid |
| `FLLM_CACHE_SCOPE` | `global` | `global`, `tenant` or `off` |

With `FLLM_CACHE_SCOPE=tenant` the namespace is the `user` field of the request. A request without a `user` field is then
**not cached at all** — no hit is better than a hit that belongs to somebody else.

## Routes and metrics

- `GET /admin/cache` — entries, bytes, hits, misses, evictions, saved prompt tokens
- `DELETE /admin/cache` — drops everything (after switching models, or when memory is needed)
- `/metrics` gains `fllm_output_cache_hits_total`, `..._misses_total`, `..._stored_total`, `..._evictions_total`,
  `..._expirations_total`, `..._saved_prompt_tokens_total`, `fllm_output_cache_bytes`, `fllm_output_cache_entries`

A hit answers with the OpenAI shape and one extra object, `fllm_cache: {hit: true, stored_at}`.

## Checkpoints of a recurrent state, and slot files

A model with recurrent layers (Qwen3.5, Qwen3-Next, LFM2, Mamba, RWKV hybrids) cannot reuse a prompt start through KV blocks alone: the state at the end of the shared start has to be copied out. The scheduler keeps such checkpoints at the shared start a request announces, at the last block boundary before the last user message of a chat (so editing it resumes there), spread through a very long prompt, one chunk before the end of the prompt, and at the end of the prompt. Eviction under the memory budget (`FLLM_STATE_CACHE`) keeps the longest, most recently used ones, which leaves a useful spread of one long prompt instead of only its oldest end. Checkpoints only split prompt chunks at whole block boundaries, and only in prompts longer than one chunk for the spread and near-tail ones, so a short prompt keeps its single chunk.

The copies are exact, so a prompt that continues from one gets the probabilities of a full read. `FLLM_STATE_TIER=1` rounds them to 8 bits instead: about 3.8 times as many fit into the budget, and the answer can change. Measured with Qwen3.5-0.8B on the processor and prompts of 91 to 1037 tokens, the log-probabilities of the ten most likely first tokens moved by up to 0.64 with rounded copies and by 0 with exact ones.

With a KV disk tier configured (`FLLM_KV_DISK_DIR`), the exact state of an unsalted checkpoint is also written beside its KV blocks (own budget `FLLM_STATE_DISK_BYTES`, default 2 GiB, versioned format with the model identity inside). After a restart the next prompt that starts like an earlier one restores the state from disk instead of reading the history again; a damaged or foreign file is ignored with a log line and the prompt is read in full. Checkpoints of requests with a `cache_salt` are never written: the salt is not known after a restart, and a file would name a tenant's prompt length.

`POST /slots/{id}?action=save|restore|erase` with `{"filename": "..."}` saves the prompt cache of a slot (its KV blocks, and for a recurrent model its state checkpoint at the end of the prompt) to a file in the directory of `--slot-save-path`, in the llama.cpp request and answer shape (`id_slot`, `filename`, `n_saved`/`n_restored`/`n_erased`, `n_written`/`n_read`, `timings`). Without `--slot-save-path` the actions answer that they are off. The filename must be a plain file name without path separators. A prompt read under a `cache_salt` cannot be saved, and a file of another model or KV layout is refused by name.

With the boundary checkpoint the tokens read again are the edited last message plus the block remainder, and a restore moves one state (from RAM, a copy; from disk, one file read) instead of the whole prompt. The floor of a continued chat is reading only the tokens that changed plus one state copy. On LFM2-350M Q8_0 (release, CPU, three alternating rounds against the previous build): a short edited last message 0.14-0.23 s against 3.7-3.9 s, a long one 0.79-1.02 s against 4.2-4.7 s, and a cold 6000-word prompt 22.7 s on both.

A slot is assigned when a request is admitted: the `id_slot` a request names when that slot is free, otherwise a free slot (a busy hinted slot waits behind the running request, as in llama.cpp). The answer names the slot the request really ran on, and `GET /slots` shows the same; beam hypotheses and output-cache replays held no slot and name none. An `id_slot` outside `0..max_seqs` is refused (400) instead of growing the server.

## What it is not

It is not a semantic cache: only the *same* request is a hit. Near-duplicate questions are the domain of the prefix cache
(which saves the prefill) and of a semantic cache that would have to be opt-in — a plausible wrong answer is worse than a
slower right one.

## Limits

- A streamed request reads the cache and fills it. A hit is replayed through the same code that delivers a generated stream
  (the stored tokens are fed to it as events), so the chunks, the reasoning and tool handling, the stop strings and the usage
  chunk are those of a live generation. A stream stores its answer only when every choice has finished: a client that goes away
  half way, or an error, leaves nothing behind. A stream that asks for `logprobs` stays out (the numbers of a stream are not kept).
  Streams that arrive while the same request is still being generated are not merged: each of them computes (merging them
  needs a live feed from the generating request and is not built).
- Tool calls are not stored (their answer has a different shape), which is why requests with `tools` never take part.
- `logprobs` are stored with the answer and replayed with it, so those requests do take part — the numbers belong in the key
  and in the entry, otherwise a replayed answer would claim probabilities it never had.

## Related switches

Two more knobs decide how much state is shared between requests:

| variable | default | meaning |
| --- | --- | --- |
| `FLLM_PREFIX_SALT` | empty | separates prefix-block identities between deployments: two servers with different salts can never reuse each other's KV blocks, even for identical prompts |
| `FLLM_PREFIX_CACHE` | on | `off` disables the prefix cache completely: no KV block is taken from or given to another request. Use it when requests of different tenants must never share state — the cheaper variant is one process per tenant. |
| `FLLM_PREEMPTION` | `recompute` | `swap` moves the KV blocks of a preempted sequence into host memory instead of throwing them away and prefilling again. `swap` needs a backend that can copy KV blocks; without that the server says so and keeps recomputing. |

**Per-request isolation is `cache_salt`:** a string or number in the request body. It seeds that request's prefix chain and it
is part of the output-cache key, so two callers with different salts never share an answer or a KV block. Requests without it
keep the historical behaviour (one namespace per process).

**Per-deployment isolation is a salt:** `FLLM_PREFIX_SALT=<name>` seeds every prefix chain, so two servers cannot share
blocks even if they see the same prompt. It is per process, not per key — a deployment that serves several tenants from one
process needs one process per tenant (or `FLLM_PREFIX_CACHE=off`).

**Tenant isolation is honest, not implied:** `FLLM_CACHE_SCOPE=tenant` scopes the *output* cache per `user`, but the prefix
cache still shares KV blocks between requests of different tenants. Real isolation means `FLLM_PREFIX_CACHE=off` or one
server per tenant; the server prints a warning when a tenant scope meets a running prefix cache.

The prefix cache and the output cache answer different questions: the prefix cache saves the prefill of a shared beginning and
is always safe, the output cache saves the whole generation but only for requests whose answer is determined.

## Draining before a restart

`POST /admin/drain` lets a server finish what it is doing and refuse anything new: every inference route answers 503 with
`Retry-After: 30`, and `/ready` reports `draining` so a load balancer takes the instance out of rotation. `DELETE
/admin/drain` takes it back in. That is what makes a rolling restart (`maxSurge: 1, maxUnavailable: 0` in the Kubernetes
manifest) safe: the old pod stops receiving work before it stops.

## One place for the effective settings

`GET /admin/config` answers what the server is actually running with: model and cache identity, context and sequence limits,
ready/draining, the output-cache statistics, whether the prefix cache is on, which preemption policy is active, the telemetry
and coalescing counters, and the sandbox state. Useful when a deployment behaves differently from what the environment
suggests — the answer comes from the process, not from the manifest.

## Settings page and the admin right

Every option above is also on **Settings > Engine** in the app. The page saves them on this computer and the server uses them after its next start
(the page has a button for that); an option that the environment of the server sets wins and is listed on the page as such.

The `/admin/*` routes answer this computer, and any machine that sends an API key with the **admin right**. Keys given with `--api-key` have it. Keys made
on the Studio page (Settings > Server and API) have it only when "Admin" is ticked. While keys are in use, only an admin key (or this computer) can make
or remove keys. An API key for chatting does not open any of this.
