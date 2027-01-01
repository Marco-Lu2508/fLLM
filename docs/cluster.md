# Running fLLM as a server for many people

One engine serves one model on one machine well. This page is how a company runs it for
hundreds of people: several engines behind the router, tenant keys with budgets, usage
records, metrics and traces, a rolling update that drops nothing, and the runbook for the
day something goes wrong. The yardstick is an 8-card node class (for example 8x AMD
Instinct MI355X) serving a few hundred users; everything here also works on one CPU node
with a tiny model, which is how the tests run it.

## From an empty node to a running service

On one node, with Docker:

```bash
# 1. put a model file where the compose file can see it
mkdir -p models && cp model.gguf models/

# 2. start the engine and the router in front of it (read-only root filesystems)
FLLM_MODEL=model.gguf FLLM_API_KEY=$(openssl rand -hex 16) \
  docker compose -f compose.cluster.yml up -d

# 3. the router answers health, stats and metrics; the engine is behind it
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/router/stats
curl http://127.0.0.1:8080/router/metrics

# 4. a request through the router (the tenant key from step 2)
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $FLLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"model.gguf","messages":[{"role":"user","content":"Say hello."}],"max_tokens":16}'
```

The response carries `x-fllm-backend` (which engine answered), `x-fllm-tenant` (the key
label) and `traceparent` (the trace id). On systemd the same pair runs as
`fllm.service` + `fllm-router.service` (`contrib/systemd/`); on Kubernetes the Helm chart
in `deploy/helm/fllm` and the plain manifests in `deploy/k8s` do the same. A GPU node uses
`docker/Dockerfile.cuda` or `docker/Dockerfile.rocm` for the engine image; the router is in
every image beside the engine.

## The router

`fllm-router` is a library module (`rust/engine/src/router/`) with a thin binary. Routing
decides in this order, per request:

1. **Session stickiness.** The same conversation (same prefix hash over its turns) stays on
   the backend it started on, while that backend is routable.
2. **Advertised prefix blocks.** The engine serves `GET /admin/prefix-blocks`: the chain
   hashes of the blocks its prefix cache holds. The router recomputes the chain of a token-id
   prompt with the engine's own hashing and picks the backend with the longest advertised
   prefix. Salted or media requests never take this path (their blocks live under another
   identity); they keep the text-hash pick.
3. **Weighted, load-aware hash pick.** New sessions spread by backend weight (and canary
   share, below); among near-equal backends the lightest (reported plus in-flight) wins.

Health is active and passive: the router probes `GET /health` of every backend every
`health_interval` (default 5 s), refreshes the load each backend reports
(`fllm_requests_waiting`/`running`) and its advertised blocks, and records the outcome of
every forwarded request. A circuit breaker opens over the last 20 outcomes at a failure
share of 0.5 or more, stays open 30 s, then lets one half-open probe through. A retry happens
only before the first byte (a connect error or a 5xx with no body yet), once, on a second
backend; a stream that already started is never replayed. `POST /router/drain {"url": ...}`
stops new work on one backend while its streams finish. `POST /router/reload` re-reads the
`--config` file and swaps it in; requests in flight keep their backend object.

Disaggregated prefill/decode (`--prefill` / `--decode`) works as before: the prefill server
computes the prompt, pushes its KV blocks to the decode server, and the decode server
generates. See [router.md](router.md).

### Overhead

Per request the router parses the JSON body once (prefix, model gate, usage count), hashes
it, admits it to the fair queue and copies the headers. The added latency at many open
streams is measured by `scripts/bench_router.py` against stand-in backends; its numbers
belong in the change description of the run that produced them, not as a standing claim here.

### Configuration

Flags (the old form still works) or a JSON file (`--config FILE`, reloaded by
`POST /router/reload`). A config file must not carry a secret: tenant keys come from the
environment (`key_env`) or a file (`key_file`):

```json
{
  "listen": "0.0.0.0:8080",
  "admin_listen": "127.0.0.1:9090",
  "backends": [
    {"url": "http://node1:8000", "model": "llama", "weight": 2},
    {"url": "http://node2:8000", "model": "llama", "weight": 2, "canary_weight": 0.1}
  ],
  "queue_capacity": 2048,
  "api_keys": [
    {"label": "team-a", "key_env": "FLLM_TEAM_A_KEY", "models": ["llama"], "priority": 1,
     "requests_per_minute": 120, "concurrency": 8}
  ]
}
```

Two routers side by side share nothing (all state is per process), so a second router is a
second independent front door. Four settings bound every wait, all in the config file (and as
flags): `request_timeout_secs` (default 600) is the time to a backend's response head and the
longest gap between two pieces of a stream — a healthy stream of any length survives it, a
backend that stops answering ends after it. An answer without streaming arrives in one piece,
so the same span limits its whole generation: a longer one ends with 504. It is not computed
again on a second backend and does not count as a failure of the backend, so long requests of
one user never close a healthy backend to the others. Ask for long answers with `stream: true`. `queue_timeout_secs` (default 120, per tenant too)
bounds how long a request may wait for a free place in the fair queue; past it the answer is
429 with a `Retry-After` from the measured completion rate and a message that says the request
waited too long. `drain_seconds` (default 30) bounds how long in-flight streams may finish
after SIGTERM, and `connect_drain_secs` (default 5) how long new connections are still accepted
after SIGTERM while `/ready` already answers 503 (see Rolling update). Admin request bodies
arrive within `admin_body_timeout_secs` (default 10) or the request ends 408.

## Tenants

A tenant is an API key with a name, a role (admin / user / telemetry), allowed models,
rate limits (requests and tokens per minute, requests and tokens per day, output tokens
per minute), a concurrency limit, a priority class, a budget and an expiry. Keys are stored
as SHA-256 digests only (the key store file holds no secret); the secret is shown once, when
the key is made or rotated.

```bash
# create (the secret is generated and returned once in "api_key")
curl -X POST http://engine:8000/admin/keys -H "Authorization: Bearer $ADMIN_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"label":"team-a","role":"user","requests_per_minute":120,
       "tenant":{"allowed_models":["llama"],"concurrency":8,"priority":1,
                 "tokens_per_day":5000000,"budget_micro":10000000}}'

# rotate (the old secret stops at once)
curl -X POST http://engine:8000/admin/keys/team-a/rotate -H "Authorization: Bearer $ADMIN_KEY"

# list (digests, limits, budget left; never a secret)
curl http://engine:8000/admin/keys -H "Authorization: Bearer $ADMIN_KEY"
```

The budget is one micro-unit per token, per day: `budget_micro` tokens may run per day.
A model outside the allow list answers 403 with both names; an expired key answers 401 with
its label; a spent limit answers 429 with `Retry-After`. A full fair queue answers the same
429 (the queue shares between tenants by priority class: weight `priority + 2`, clamped
1..=8, so a priority-2 tenant runs two admissions for every one of a priority-0 tenant while
both wait).

OIDC/JWT login is an option: `--oidc-jwks FILE [--oidc-issuer URL] [--oidc-audience AUD]`
verifies RS256 bearer tokens against the JWKS file (re-read when the file changes). The
claims `fllm_models`, `fllm_requests_per_day`, `fllm_tokens_per_day`,
`fllm_output_tokens_per_minute`, `fllm_concurrency`, `fllm_priority`, `fllm_budget_micro`,
`fllm_role` and `admin` become the tenant limits of the subject. A token that does not verify
is refused, never accepted as an API key.

## Usage records and the audit log

With `--usage-log PATH` (or `FLLM_USAGE_LOG`) the engine and the router each append one JSON
object per finished request: tenant, model, prompt/completion/cached tokens, latency,
status. The writer is a bounded queue in front of one thread; when it is full, records are
dropped and counted (`fllm_usage_records_dropped_total`), visible in `/admin/usage` and in
`/metrics`. No prompt text is stored unless `--usage-include-prompt` is set, and exports
never carry it either way.

```bash
curl http://engine:8000/admin/usage -H "Authorization: Bearer $ADMIN_KEY"
curl 'http://engine:8000/admin/usage/export?format=csv' -H "Authorization: Bearer $ADMIN_KEY" -o usage.csv
curl 'http://engine:8000/admin/usage/export?format=json' -H "Authorization: Bearer $ADMIN_KEY" -o usage.json
```

Administrative actions (keys made/rotated, usage exports, drains, reloads, server exits)
land in the audit log (`--audit-log PATH`, read at `GET /admin/audit`): ids and labels only,
never a secret.

## Observability

* **Metrics.** The engine serves `/metrics` (requests, tokens, queue, KV use, tenant and
  queue rejections, usage drops) and the router `/router/metrics` (routed, refused, retries,
  per-backend requests/failures/health/in-flight). `deploy/observability/` carries a Grafana
  dashboard, alert rules and recording rules; `python3 scripts/check_observability.py`
  proves every query names a series the code really emits.
* **Traces.** One trace id per request end to end: the router mints a `traceparent`, forwards
  it, and the engine keeps it; both export OTLP/HTTP JSON spans (`FLLM_OTEL_ENDPOINT`, see
  [telemetry.md](telemetry.md)) under the same trace id.
* **Logs.** `--log-format json` (see [configuration.md](configuration.md)); access lines carry
  `request_id` and `trace_id`, never a key.

## Deployment

* **Docker.** `docker/Dockerfile` (CPU), `docker/Dockerfile.cuda`, `docker/Dockerfile.rocm`
  build the engine and the router, run non-root (uid 1000), and need no writable root
  filesystem (mount the state volume). `compose.yml` / `compose.cuda.yml` run one engine;
  `compose.cluster.yml` runs a node (engine + router) read-only with all caps dropped.
* **Kubernetes.** The Helm chart (`deploy/helm/fllm`) carries the NVIDIA and AMD device-plugin
  resources, probes sized for a long model load, a PodDisruptionBudget, queue-length
  autoscaling (HPA on `fllm_requests_waiting`), a shared model cache (one ReadOnlyMany claim
  for every replica) and a LeaderWorkerSet template for one multi-node group. The plain
  manifests in `deploy/k8s` do the same without Helm.
* **systemd.** `contrib/systemd/fllm.service` (engine) and `fllm-router.service` (router),
  hardened (read-only system, private tmp, no new privileges).
* **Slurm.** `contrib/slurm/fllm-cluster.slurm` starts one engine per node plus the router on
  the leader.

Lint each before you ship it: `helm lint` + `helm template`, `kubeconform` (or
`kubectl apply --dry-run=client`), `systemd-analyze verify`, `docker compose config`, and
`docker build` of the CPU image. SBOM of an image: `docker buildx build --sbom=true` (the
buildkit SBOM attestation) or `syft <image> -o spdx-json`.

## Rolling update

1. Start the new version beside the old one (new pod / new node; the router already knows
   both backends through discovery or a reload).
2. Drain the old backend: `POST /router/drain {"url": "http://old:8000"}`. Its streams finish;
   new sessions land on the new backend.
3. When its in-flight count reaches 0 (`/router/stats`), stop it. A request that was running
   is never cut by the drain; a client that goes away mid-stream is counted, not replayed.
4. `POST /router/reload` after a config change: backends, tenants and weights swap under the
   lock; in-flight streams keep their backend object.

On SIGTERM the router drains in three spans (the order matters to a load balancer and to
Kubernetes): from the signal on, `/ready` answers 503 at once and new inference work is refused
with "retry on another router", but the listener stays open for `connect_drain_secs` so a new
connection still learns that instead of "connection refused"; then the listener closes and the
open streams finish, for at most `drain_seconds` in total from the signal; what is still running
at the deadline is cut and the last log line says how many streams were cut. Set
`terminationGracePeriodSeconds` in Helm and k8s larger than `connect_drain_secs` +
`drain_seconds` plus a margin (the chart sets 105 s for the defaults 5 + 30 on the engine side
and the router manifest 50 s for 5 + 30 with headroom; raise both if you raise the spans). The
engine drains the same way (`--shutdown-grace`, default 30 s): readiness drops at once, the
listener stays for a short span, in-flight requests finish within the grace.

## Load and capacity

`scenarios/company-load.json` describes a company day (short chats, long documents, agents
with a shared tool prefix) with the three `bench-serve` commands that measure it.
`scenarios/capacity.py` turns users, requests per day and tokens per request into cards:

```
cards = ceil((prompt_tokens / prefill_tok_s_per_card + output_tokens / decode_tok_s_per_card)
             / (workday_seconds * target_utilization))
```

with the busiest hour taken at `--peak-factor` over the average. Measure the two
throughputs on one node first (`fllm-rs bench-serve`), then size the fleet.

## Security

* TLS to clients (`--tls-cert`/`--tls-key`) and mTLS to the backends (`--tls-ca` plus the
  router identity on the router side) keep traffic off the wire in clear text.
* The admin surface (`/admin/*`, key management, usage and audit reads) can live on its own
  listener (`--admin-port N` on the engine, `--admin-listen` on the router); the public
  listeners refuse those paths with 404.
* A router on loopback behind a forwarding proxy on the same machine (nginx passing
  everything on) would offer its admin routes to the world: with no tenant key configured
  the router refuses admin requests that carry `X-Forwarded-For` or `Forwarded`. Configure
  tenants (one of them admin), or do not forward the admin paths.
* Request size limits: `--max-body-size` on the engine, `--max-body-size` equivalent
  (`max_body_bytes`) on the router; a body over the limit answers 400 before any work.
* Secrets come from files or the environment (`--api-key-file`, `key_env`, `key_file`) and
  never appear in logs, metrics, the key store or the audit log.

## Runbook

What to do when ...

* **... the queue rejects (429 `queue_full`).** The admission queue is full:
  `fllm_queue_rejections_total` rises and `Retry-After` tells clients when to retry. Add
  replicas (the HPA does this by queue length), raise `--max-seqs` or `--max-queue` on the
  engines, and check `--max-batched-tokens`. A slow node shows here first: one backend with
  a deep in-flight count while the others idle means the pick already avoided it, so it is
  draining or down in health, not slow in secret.
* **... a tenant is refused (429 `rate_limit_exceeded`, concurring or budget).** Read the
  tenant at `GET /admin/keys`: `budget` shows what is left today. Raise the limit, rotate
  the key for a new day budget, or tell the tenant its `Retry-After` (midnight UTC for a
  day budget).
* **... usage records drop (`fllm_usage_records_dropped_total` rises).** The writer queue is
  full: the disk is slow or full. Check the volume of `--usage-log`; the drop counter names
  the loss, the records themselves are gone (counted, never reconstructed).
* **... a backend is skipped everywhere (`fllm_router_backend_healthy` 0).** Read
  `/router/stats`: health down (its `/health` fails: process dead, disk full, model failed
  to load) or breaker open (many failures: check its logs; the half-open probe after 30 s
  decides). A full disk on the engine shows as load failures and a stuck `/ready`.
* **... a node dies during streams.** The router retries only before the first byte; a stream
  that started on the dead node ends for that client. Clients reconnect and land on a healthy
  backend (session stickiness re-picks; the prefix cache there is cold, the answer is the
  same). Nothing was written half-way: usage records are counted at the end of a stream, so
  a cut stream leaves one record with its final token counts, or none when the client left
  before the usage chunk.
* **... the disk fills.** The engine refuses new work through its own limits first; the
  usage/audit writers drop and count. Free the model cache (shared claim: one copy serves
  every replica) or the records volume, then un-drain the backend.
* **... a slow node drags the fleet.** Its reported waiting rises; the load-aware pick skips
  it while a lighter backend is free. Drain it (`POST /router/drain`), read its
  `fllm_requests_waiting` and thread counts on `/metrics`, fix or replace it, then undrain.
* **... a rolling update must not fail a request.** Drain first (above); never stop a backend
  with in-flight work. The config reload swaps backends under the lock, so a weight change
  or a new tenant key needs no restart.
