//! `fllm-router`: a small HTTP router in front of several fLLM servers.
//!
//! Why it exists: the prefix cache of a server only helps the requests that land on *that* server. A plain round robin
//! spreads one conversation over every backend and every one of them has to prefill the same system prompt. This router
//! keeps the cache useful across a fleet: it asks the backends which prefix blocks they hold, sticks a session to its
//! backend, spreads new sessions by weight (with canary shares), queues fairly between tenants, and keeps health with
//! active checks plus a circuit breaker. The implementation lives in `fllm_engine::router`; this binary is a shell.
//!
//! ```text
//! fllm-router --listen 127.0.0.1:8080 --backend http://10.0.0.5:8000 --backend http://10.0.0.6:8000
//! fllm-router --config router.json
//! ```
//!
//! **Disaggregated prefill / decode** (`--prefill URL` and `--decode URL`, each repeatable): a chat or completion request is first prefilled
//! on a prefill server (the same prefix-hash choice as above, so a prefill server keeps its prefix cache warm), whose KV blocks are pushed to
//! the decode server chosen for the request (`/admin/disagg/export`, `/admin/disagg/import`); then the original request goes to the decode
//! server, which finds the prompt in its prefix cache and only computes the last partial block. If any step of the hand-over fails the decode
//! server simply prefills the prompt itself: the answer is the same, only slower. The answer carries `x-fllm-disagg: transferred|fallback`.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    fllm_engine::router::main().await
}
