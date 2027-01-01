//! OpenTelemetry traces through the router: one trace per request, the router span as the
//! parent of the engine span. The trace id rides in the `traceparent` header to the backend
//! (which keeps an incoming valid one), and the router exports its own spans with the engine
//! exporter (`crate::telemetry`, OTLP/HTTP JSON) when `FLLM_OTEL_ENDPOINT` is set — both
//! spans then share one trace id in the collector.
use std::sync::atomic::{AtomicU64, Ordering};

use crate::telemetry::{Attr, SpanBuilder, Tracer};

pub struct RouterTracer {
    inner: Tracer,
    counter: AtomicU64,
}

impl RouterTracer {
    pub fn from_env() -> RouterTracer {
        RouterTracer { inner: Tracer::from_env(), counter: AtomicU64::new(0) }
    }

    pub fn enabled(&self) -> bool {
        self.inner.enabled()
    }

    pub fn sent(&self) -> u64 {
        self.inner.sent()
    }

    /// A fresh traceparent for one request: the trace id is the request counter mixed with
    /// the wall clock (unique per process), the span id the counter.
    pub fn traceparent(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let mixed = n.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ nanos.rotate_left(23);
        format!("00-{:032x}-{:016x}-01", mixed as u128 | ((n as u128) << 64), mixed ^ 0xA5A5_A5A5_5A5A_5A5A)
    }

    /// Records the router span of a finished request. The trace id of the span is the one
    /// of `traceparent`, so the engine span (exported by the backend under the same header)
    /// joins this trace.
    #[allow(clippy::too_many_arguments)]
    pub fn record(&self, traceparent: &str, route: &str, backend: &str, tenant: &str, model: &str, status: u16, prompt_tokens: u64, completion_tokens: u64) {
        let span = SpanBuilder::new("fllm-router")
            .text("traceparent", traceparent)
            .text("http.route", route)
            .text("fllm.backend", backend)
            .text("fllm.tenant", tenant)
            .text("gen_ai.request.model", model)
            .int("http.status_code", i64::from(status))
            .int("prompt_tokens", prompt_tokens as i64)
            .int("completion_tokens", completion_tokens as i64)
            .attr("stream", Attr::Bool(route.contains("stream")));
        let span = if status >= 400 { span.fail() } else { span };
        self.inner.record(span.finish());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traceparents_are_well_formed_and_unique() {
        let tracer = RouterTracer::from_env();
        let first = tracer.traceparent();
        let second = tracer.traceparent();
        assert_ne!(first, second);
        for value in [&first, &second] {
            let parts: Vec<&str> = value.split('-').collect();
            assert_eq!(parts.len(), 4, "{value}");
            assert_eq!(parts[0], "00");
            assert_eq!(parts[1].len(), 32);
            assert_eq!(parts[2].len(), 16);
        }
    }
}
