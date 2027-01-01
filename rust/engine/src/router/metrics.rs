//! The metrics of the router: the counters of the proxy and one gauge per backend.
//! The names extend the old three (`fllm_router_*`); the old names keep their meaning.
use std::sync::atomic::{AtomicU64, Ordering};

use super::backend::Backend;

#[derive(Default)]
pub struct RouterMetrics {
    /// Requests forwarded (first attempt that reached a backend).
    pub routed: AtomicU64,
    /// Requests the router refused before forwarding (no backend, queue full, model not allowed).
    pub refused: AtomicU64,
    /// Retries on a second backend before the first byte.
    pub retries: AtomicU64,
    /// Streaming responses cut off by the client going away.
    pub client_cut: AtomicU64,
    /// Streaming responses cut short by the backend dying mid-stream.
    pub backend_cut: AtomicU64,
    /// Requests counted per tenant (labels carry the tenant id).
    pub tenant_requests: AtomicU64,
}

impl RouterMetrics {
    pub fn render(&self, backends: &[std::sync::Arc<Backend>]) -> String {
        let mut out = String::new();
        let counter = |out: &mut String, name: &str, help: &str, value: u64| {
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"));
        };
        counter(&mut out, "fllm_router_routed_total", "Requests the router forwarded", self.routed.load(Ordering::Relaxed));
        counter(&mut out, "fllm_router_refused_total", "Requests the router refused before forwarding", self.refused.load(Ordering::Relaxed));
        counter(&mut out, "fllm_router_retries_total", "Retries on a second backend before the first byte", self.retries.load(Ordering::Relaxed));
        counter(&mut out, "fllm_router_client_cut_total", "Streaming responses the client cut off", self.client_cut.load(Ordering::Relaxed));
        counter(&mut out, "fllm_router_backend_cut_total", "Streaming responses cut short by the backend dying", self.backend_cut.load(Ordering::Relaxed));
        counter(&mut out, "fllm_router_streams_cut_total", "Streaming responses the client cut off (alias of fllm_router_client_cut_total)", self.client_cut.load(Ordering::Relaxed));
        out.push_str("# HELP fllm_router_backend_requests_total Requests forwarded to one backend\n# TYPE fllm_router_backend_requests_total counter\n");
        for backend in backends {
            out.push_str(&format!("fllm_router_backend_requests_total{{backend=\"{}\"}} {}\n", backend.url(), backend.requests.load(Ordering::Relaxed)));
        }
        out.push_str("# HELP fllm_router_backend_failures_total Failures per backend\n# TYPE fllm_router_backend_failures_total counter\n");
        for backend in backends {
            out.push_str(&format!("fllm_router_backend_failures_total{{backend=\"{}\"}} {}\n", backend.url(), backend.failures.load(Ordering::Relaxed)));
        }
        out.push_str("# HELP fllm_router_backend_healthy Whether the backend is used right now (1) or was skipped (0)\n# TYPE fllm_router_backend_healthy gauge\n");
        for backend in backends {
            out.push_str(&format!("fllm_router_backend_healthy{{backend=\"{}\"}} {}\n", backend.url(), u8::from(backend.is_routable())));
        }
        out.push_str("# HELP fllm_router_backend_in_flight Requests running on one backend\n# TYPE fllm_router_backend_in_flight gauge\n");
        for backend in backends {
            out.push_str(&format!("fllm_router_backend_in_flight{{backend=\"{}\"}} {}\n", backend.url(), backend.in_flight()));
        }
        out.push_str("# HELP fllm_router_backend_draining Whether one backend drains (1) or serves (0)\n# TYPE fllm_router_backend_draining gauge\n");
        for backend in backends {
            out.push_str(&format!("fllm_router_backend_draining{{backend=\"{}\"}} {}\n", backend.url(), u8::from(backend.draining())));
        }
        out
    }
}
