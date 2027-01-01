//! Per-server Prometheus counters and inference observations, without exporter dependencies.
use axum::{
    body::{Body, HttpBody},
    extract::{Request, State},
    middleware::Next,
    response::Response,
};
use std::{
    collections::VecDeque,
    fmt::Write,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc, OnceLock,
    },
    time::Instant,
};

const BOUNDS: [f64; 16] = [
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0,
];
pub struct Histogram {
    bins: [AtomicU64; 17],
    sum_ns: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self::new()
    }
}
impl Histogram {
    pub fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_ns: AtomicU64::new(0),
        }
    }
    pub fn observe(&self, seconds: f64) {
        let bin = BOUNDS
            .iter()
            .position(|&bound| seconds <= bound)
            .unwrap_or(BOUNDS.len());
        self.bins[bin].fetch_add(1, Relaxed);
        self.sum_ns.fetch_add((seconds * 1e9) as u64, Relaxed);
    }
    /// Count, mean and the p50/p95 read off the buckets, interpolated inside the bucket the
    /// way Prometheus' `histogram_quantile` does (uniform assumption inside the bucket, first
    /// bucket from 0). A percentile in the overflow bucket (above the greatest bound) reads
    /// `f64::INFINITY`; the caller words that as "over 120 s", never as a made-up number.
    pub fn summary(&self) -> Option<(u64, f64, f64, f64)> {
        let counts: Vec<u64> = self.bins.iter().map(|b| b.load(Relaxed)).collect();
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return None;
        }
        let mean = self.sum_ns.load(Relaxed) as f64 / 1e9 / total as f64;
        let at = |pct: f64| -> f64 {
            let rank = pct * total as f64;
            let mut seen = 0.0f64;
            for (i, c) in counts.iter().enumerate() {
                let c = *c as f64;
                if c == 0.0 {
                    continue;
                }
                if seen + c >= rank {
                    if i >= BOUNDS.len() {
                        return f64::INFINITY;
                    }
                    let lo = if i == 0 { 0.0 } else { BOUNDS[i - 1] };
                    let hi = BOUNDS[i];
                    let within = if c > 0.0 { (rank - seen) / c } else { 0.0 };
                    return lo + (hi - lo) * within.clamp(0.0, 1.0);
                }
                seen += c;
            }
            f64::INFINITY
        };
        Some((total, mean, at(0.50), at(0.95)))
    }

    /// `labels` is empty or `key="value"`; it goes in front of `le` and on the sum and count lines.
    fn render(&self, name: &str, help: &str, labels: &str, out: &mut String) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let separator = if labels.is_empty() { "" } else { "," };
        let mut count = 0;
        for (i, bin) in self.bins.iter().enumerate() {
            count += bin.load(Relaxed);
            let bound = BOUNDS
                .get(i)
                .map_or_else(|| "+Inf".into(), |n| n.to_string());
            let _ = writeln!(out, "{name}_bucket{{{labels}{separator}le=\"{bound}\"}} {count}");
        }
        let braces = if labels.is_empty() { String::new() } else { format!("{{{labels}}}") };
        let _ = writeln!(
            out,
            "{name}_sum{braces} {:.9}\n{name}_count{braces} {count}",
            self.sum_ns.load(Relaxed) as f64 / 1e9
        );
    }
}

/// `finished_reason` label values and their slot in `Metrics::finished`.
const FINISH_REASONS: [(&str, usize); 3] = [("stop", 0), ("length", 1), ("abort", 2)];

pub struct Metrics {
    started: Instant,
    requests: AtomicU64,
    queued: AtomicU64,
    running: AtomicU64,
    waiting: AtomicU64,
    processed: AtomicU64,
    generated: AtomicU64,
    mtp_proposed: AtomicU64,
    jump_tokens: AtomicU64,
    jump_steps: AtomicU64,
    mtp_accepted: AtomicU64,
    spec_steps: AtomicU64,
    spec_proposed: AtomicU64,
    spec_accepted: AtomicU64,
    spec_emitted: AtomicU64,
    spec_draft_ns: AtomicU64,
    spec_verify_ns: AtomicU64,
    prefix_hits: AtomicU64,
    kv_used: AtomicU64,
    kv_total: AtomicU64,
    errors: [AtomicU64; 600],
    rate_buckets: [AtomicU64; 10],
    prompt_rate_buckets: [AtomicU64; 10],
    first_token: Histogram,
    duration: Histogram,
    queue_time: Histogram,
    e2e: Histogram,
    inter_token: Histogram,
    prompt_tokens: AtomicU64,
    finished: [AtomicU64; 3],
    model_name: OnceLock<String>,
    queue_wait: Histogram,
    preemptions: AtomicU64,
    timeouts: AtomicU64,
    kv_resident_hits: AtomicU64,
    kv_resident_misses: AtomicU64,
    kv_resident_bytes: AtomicU64,
    kv_resident_evictions: AtomicU64,
    /// The newest finished requests (ring of the last 32), for the telemetry snapshot.
    recent: std::sync::Mutex<VecDeque<RecentRequest>>,
}
impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}
impl Metrics {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            requests: AtomicU64::new(0),
            queued: AtomicU64::new(0),
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            generated: AtomicU64::new(0),
            mtp_proposed: AtomicU64::new(0),
            jump_tokens: AtomicU64::new(0),
            jump_steps: AtomicU64::new(0),
            mtp_accepted: AtomicU64::new(0),
            spec_steps: AtomicU64::new(0),
            spec_proposed: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_emitted: AtomicU64::new(0),
            spec_draft_ns: AtomicU64::new(0),
            spec_verify_ns: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            kv_used: AtomicU64::new(0),
            kv_total: AtomicU64::new(0),
            errors: std::array::from_fn(|_| AtomicU64::new(0)),
            rate_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            prompt_rate_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            first_token: Histogram::new(),
            duration: Histogram::new(),
            queue_time: Histogram::new(),
            e2e: Histogram::new(),
            inter_token: Histogram::new(),
            prompt_tokens: AtomicU64::new(0),
            finished: std::array::from_fn(|_| AtomicU64::new(0)),
            model_name: OnceLock::new(),
            queue_wait: Histogram::new(),
            preemptions: AtomicU64::new(0),
            timeouts: AtomicU64::new(0),
            kv_resident_hits: AtomicU64::new(0),
            kv_resident_misses: AtomicU64::new(0),
            kv_resident_bytes: AtomicU64::new(0),
            kv_resident_evictions: AtomicU64::new(0),
            recent: std::sync::Mutex::new(VecDeque::with_capacity(33)),
        }
    }
    /// The `model_name` label of the `vllm:*` series.
    pub fn set_model_name(&self, name: &str) {
        let _ = self.model_name.set(name.to_owned());
    }
    /// Seconds a request waited between admission and the scheduler thread accepting it.
    pub fn queue_time(&self, seconds: f64) {
        self.queue_time.observe(seconds);
    }
    pub fn prompt_tokens(&self, n: usize) {
        self.prompt_tokens.fetch_add(n as u64, Relaxed);
        self.add_to_rate_buckets(&self.prompt_rate_buckets, n as u64);
    }
    fn add_to_rate_buckets(&self, buckets: &[AtomicU64; 10], n: u64) {
        // One atomic word holds a seconds-since-start stamp and its token count.
        let second = self.started.elapsed().as_secs();
        let stamp = (second + 1) << 32;
        let bucket = &buckets[second as usize % 10];
        #[allow(deprecated)] // renamed to try_update in newer toolchains
        let _ = bucket.fetch_update(Relaxed, Relaxed, |old| {
            Some(if old & !0xffff_ffff == stamp {
                stamp | (old as u32).saturating_add(n as u32) as u64
            } else {
                stamp | n
            })
        });
    }
    fn rate_from_buckets(&self, buckets: &[AtomicU64; 10]) -> f64 {
        let now = self.started.elapsed();
        let second = now.as_secs();
        let tokens: u64 = buckets
            .iter()
            .map(|bucket| {
                let word = bucket.load(Relaxed);
                let stamp = word >> 32;
                if stamp > second.saturating_sub(9) && stamp <= second + 1 {
                    word as u32 as u64
                } else {
                    0
                }
            })
            .sum();
        tokens as f64 / now.as_secs_f64().clamp(1.0, 10.0)
    }
    /// KV pool blocks in use and in total, as the worker's last snapshot stored them.
    pub fn kv_blocks(&self) -> (u64, u64) {
        (self.kv_used.load(Relaxed), self.kv_total.load(Relaxed))
    }
    fn kv_usage(&self) -> f64 {
        let total = self.kv_total.load(Relaxed);
        if total == 0 {
            0.0
        } else {
            self.kv_used.load(Relaxed) as f64 / total as f64
        }
    }
    /// The same measurements under the names and labels vLLM exports, for dashboards built for vLLM.
    pub fn render_vllm(&self) -> String {
        let model = self
            .model_name
            .get()
            .map_or("", String::as_str)
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let labels = format!("model_name=\"{model}\"");
        let mut out = String::new();
        let gauges = [
            ("vllm:num_requests_running", "Requests currently executing", self.running.load(Relaxed) as f64),
            (
                "vllm:num_requests_waiting",
                "Requests waiting for a sequence slot",
                (self.waiting.load(Relaxed) + self.queued.load(Relaxed)) as f64,
            ),
            ("vllm:kv_cache_usage_perc", "KV cache usage; 1 means 100 percent", self.kv_usage()),
            ("vllm:gpu_cache_usage_perc", "Deprecated vLLM name of vllm:kv_cache_usage_perc", self.kv_usage()),
        ];
        for (name, help, value) in gauges {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} gauge\n{name}{{{labels}}} {value}");
        }
        let counters = [
            ("vllm:prompt_tokens_total", "Number of prefill tokens processed", self.prompt_tokens.load(Relaxed)),
            ("vllm:generation_tokens_total", "Number of generation tokens processed", self.generated.load(Relaxed)),
            ("vllm:prefix_cache_hits_total", "Admissions that reused cached prefix blocks", self.prefix_hits.load(Relaxed)),
        ];
        for (name, help, value) in counters {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} counter\n{name}{{{labels}}} {value}");
        }
        out.push_str("# HELP vllm:request_success_total Count of successfully processed requests\n# TYPE vllm:request_success_total counter\n");
        for (reason, index) in FINISH_REASONS {
            let _ = writeln!(
                out,
                "vllm:request_success_total{{{labels},finished_reason=\"{reason}\"}} {}",
                self.finished[index].load(Relaxed)
            );
        }
        self.first_token.render("vllm:time_to_first_token_seconds", "Time to first token in seconds", &labels, &mut out);
        self.inter_token.render(
            "vllm:time_per_output_token_seconds",
            "Time per output token (inter-token latency) in seconds",
            &labels,
            &mut out,
        );
        self.inter_token.render("vllm:inter_token_latency_seconds", "Inter-token latency in seconds", &labels, &mut out);
        self.e2e.render("vllm:e2e_request_latency_seconds", "End-to-end request latency in seconds", &labels, &mut out);
        self.queue_time.render(
            "vllm:request_queue_time_seconds",
            "Time requests spend waiting before being scheduled",
            &labels,
            &mut out,
        );
        out
    }
    pub fn queue(&self) {
        self.queued.fetch_add(1, Relaxed);
    }
    pub fn dequeue(&self) {
        // saturating: a dequeue without a matching queue (a worker command that
        // was accepted on a path that never queued) must never wrap the gauge to
        // 2^64-1, which every reader (router load pick, dashboards) would read
        // as an infinitely loaded server
        #[allow(deprecated)]
        let _ = self.queued.fetch_update(Relaxed, Relaxed, |value| Some(value.saturating_sub(1)));
    }
    /// One jump-forward step that appended `forced` grammar-forced tokens without sampling them.
    pub fn jump_forward(&self, forced: usize) {
        self.jump_tokens.fetch_add(forced as u64, Relaxed);
        self.jump_steps.fetch_add(1, Relaxed);
    }
    pub fn mtp_proposed(&self, n: usize) {
        self.mtp_proposed.fetch_add(n as u64, Relaxed);
    }
    /// Add the counters of speculative verification steps (all methods together).
    pub fn speculative(&self, delta: &crate::speculative::SpecStats) {
        self.spec_steps.fetch_add(delta.steps, Relaxed);
        self.spec_proposed.fetch_add(delta.proposed, Relaxed);
        self.spec_accepted.fetch_add(delta.accepted, Relaxed);
        self.spec_emitted.fetch_add(delta.emitted, Relaxed);
        self.spec_draft_ns.fetch_add(delta.draft_ns, Relaxed);
        self.spec_verify_ns.fetch_add(delta.verify_ns, Relaxed);
    }
    /// Prompt tokens of admitted requests (see `prompt_tokens_total` of the render).
    pub fn prompt_tokens_total(&self) -> u64 {
        self.prompt_tokens.load(Relaxed)
    }
    /// Successful admissions reusing cached prefix blocks.
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_hits.load(Relaxed)
    }
    /// Generated tokens per second over the last ten seconds (the `fllm_tokens_per_second` gauge).
    pub fn tokens_per_second(&self) -> f64 {
        self.rate_from_buckets(&self.rate_buckets)
    }
    /// Prompt tokens processed per second over the last ten seconds (same window as the generated rate).
    pub fn prompt_tokens_per_second(&self) -> f64 {
        self.rate_from_buckets(&self.prompt_rate_buckets)
    }
    pub fn speculative_totals(&self) -> crate::speculative::SpecStats {
        crate::speculative::SpecStats {
            steps: self.spec_steps.load(Relaxed),
            proposed: self.spec_proposed.load(Relaxed),
            accepted: self.spec_accepted.load(Relaxed),
            emitted: self.spec_emitted.load(Relaxed),
            draft_ns: self.spec_draft_ns.load(Relaxed),
            verify_ns: self.spec_verify_ns.load(Relaxed),
        }
    }
    /// Push one finished request onto the recent ring (bounded: the oldest falls out).
    pub fn record_recent(&self, row: RecentRequest) {
        let mut ring = self.recent.lock().unwrap_or_else(|p| p.into_inner());
        if ring.len() >= 32 {
            ring.pop_front();
        }
        ring.push_back(row);
    }

    /// The recent ring, newest last.
    pub fn recent_requests(&self) -> Vec<RecentRequest> {
        self.recent.lock().unwrap_or_else(|p| p.into_inner()).iter().cloned().collect()
    }

    /// Time to first token (seconds) over every request that produced a token: count, mean,
    /// p50 and p95 from the same histogram the Prometheus series renders. `None` before the
    /// first token, so a monitor says "not available" instead of a made-up 0.
    pub fn ttft_summary(&self) -> Option<(u64, f64, f64, f64)> {
        self.first_token.summary()
    }

    /// Seconds a sequence waited between submission and admission to the running set.
    pub fn queue_wait(&self, seconds: f64) {
        self.queue_wait.observe(seconds);
    }
    pub fn set_preemptions(&self, total: u64) {
        self.preemptions.store(total, Relaxed);
    }
    pub fn timeout(&self) {
        self.timeouts.fetch_add(1, Relaxed);
    }
    pub fn mtp_accepted(&self, n: usize) {
        self.mtp_accepted.fetch_add(n as u64, Relaxed);
    }
    pub fn processed(&self, n: usize) {
        self.processed.fetch_add(n as u64, Relaxed);
    }
    pub fn generated(&self) {
        self.generated.fetch_add(1, Relaxed);
        self.add_to_rate_buckets(&self.rate_buckets, 1);
    }
    /// KV-resident window counters (absolute totals from the decoder).
    pub fn set_kv_resident(&self, hits: u64, misses: u64, bytes: u64, evictions: u64) {
        self.kv_resident_hits.store(hits, Relaxed);
        self.kv_resident_misses.store(misses, Relaxed);
        self.kv_resident_bytes.store(bytes, Relaxed);
        self.kv_resident_evictions.store(evictions, Relaxed);
    }

    pub fn snapshot(&self, running: usize, waiting: usize, free: usize, total: usize, hits: u64) {
        self.running.store(running as u64, Relaxed);
        self.waiting.store(waiting as u64, Relaxed);
        self.kv_total.store(total as u64, Relaxed);
        self.kv_used
            .store(total.saturating_sub(free) as u64, Relaxed);
        self.prefix_hits.store(hits, Relaxed);
    }
    pub fn generation(self: &Arc<Self>) -> Generation {
        self.generation_with_prompt(0)
    }
    /// A generation that already knows its prompt length (set at admission, so the recent
    /// ring is right on every path: streamed, not streamed, aborted before `timings`, and
    /// every API shape that submits through the same two functions).
    pub fn generation_with_prompt(self: &Arc<Self>, prompt_tokens: usize) -> Generation {
        Generation {
            metrics: self.clone(),
            started: Instant::now(),
            first: None,
            last: None,
            finished: false,
            tokens: 0,
            prompt_tokens,
            diffusion_passes: 0,
            diffusion_committed: 0,
        }
    }
    pub fn embedding(self: &Arc<Self>) -> Embedding {
        self.running.fetch_add(1, Relaxed);
        Embedding(self.clone())
    }
    pub fn render(&self) -> String {
        let mut out = String::new();
        let values = [
            (
                "fllm_api_requests_total",
                "counter",
                "API requests received",
                self.requests.load(Relaxed),
            ),
            (
                "fllm_requests_running",
                "gauge",
                "Inference requests executing",
                self.running.load(Relaxed),
            ),
            (
                "fllm_requests_waiting",
                "gauge",
                "Inference requests queued for execution",
                self.waiting.load(Relaxed) + self.queued.load(Relaxed),
            ),
            (
                "fllm_processed_tokens_total",
                "counter",
                "Prompt token rows processed, including recomputation",
                self.processed.load(Relaxed),
            ),
            (
                "fllm_generated_tokens_total",
                "counter",
                "Tokens generated by the inference runtime",
                self.generated.load(Relaxed),
            ),
            (
                "fllm_prefix_cache_hits_total",
                "counter",
                "Successful admissions reusing one or more prefix blocks",
                self.prefix_hits.load(Relaxed),
            ),
            (
                "fllm_kv_cache_blocks_used",
                "gauge",
                "Allocated KV blocks, including retained prefixes",
                self.kv_used.load(Relaxed),
            ),
            (
                "fllm_kv_cache_blocks_total",
                "gauge",
                "KV block pool capacity",
                self.kv_total.load(Relaxed),
            ),
        ];
        for (name, kind, help, value) in values {
            let _ = writeln!(
                out,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
            );
        }
        let _ = writeln!(out, "# HELP fllm_jump_forward_tokens_total Tokens forced by a grammar and appended without a forward pass of their own (counted in completion tokens)
# TYPE fllm_jump_forward_tokens_total counter
fllm_jump_forward_tokens_total {}
# HELP fllm_jump_forward_steps_total Jump-forward steps (one forward pass each covers all tokens forced at that point)
# TYPE fllm_jump_forward_steps_total counter
fllm_jump_forward_steps_total {}", self.jump_tokens.load(Relaxed), self.jump_steps.load(Relaxed));
        let proposed = self.mtp_proposed.load(Relaxed);
        let accepted = self.mtp_accepted.load(Relaxed);
        let _ = writeln!(out, "# HELP fllm_mtp_proposed_tokens_total MTP candidates actually scheduled for target verification\n# TYPE fllm_mtp_proposed_tokens_total counter\nfllm_mtp_proposed_tokens_total {proposed}\n# HELP fllm_mtp_accepted_tokens_total MTP candidates accepted by the target\n# TYPE fllm_mtp_accepted_tokens_total counter\nfllm_mtp_accepted_tokens_total {accepted}\n# HELP fllm_mtp_acceptance_ratio Accepted MTP candidates divided by proposed candidates\n# TYPE fllm_mtp_acceptance_ratio gauge\nfllm_mtp_acceptance_ratio {:.6}", if proposed == 0 { 0.0 } else { accepted as f64 / proposed as f64 });
        self.queue_wait.render("fllm_queue_wait_seconds", "Time a sequence waited for admission to the running set", "", &mut out);
        let _ = writeln!(
            out,
            "# HELP fllm_preemptions_total Sequences preempted to free KV blocks or slots\n# TYPE fllm_preemptions_total counter\nfllm_preemptions_total {}\n\
             # HELP fllm_request_timeouts_total Requests aborted because their timeout passed\n# TYPE fllm_request_timeouts_total counter\nfllm_request_timeouts_total {}",
            self.preemptions.load(Relaxed),
            self.timeouts.load(Relaxed)
        );
        let spec = self.speculative_totals();
        let _ = writeln!(
            out,
            "# HELP fllm_spec_steps_total Target passes that verified speculative draft tokens
# TYPE fllm_spec_steps_total counter
fllm_spec_steps_total {}
             # HELP fllm_spec_proposed_tokens_total Draft tokens sent to verification (all speculation methods)
# TYPE fllm_spec_proposed_tokens_total counter
fllm_spec_proposed_tokens_total {}
             # HELP fllm_spec_accepted_tokens_total Draft tokens accepted by the target
# TYPE fllm_spec_accepted_tokens_total counter
fllm_spec_accepted_tokens_total {}
             # HELP fllm_spec_acceptance_ratio Accepted divided by proposed draft tokens
# TYPE fllm_spec_acceptance_ratio gauge
fllm_spec_acceptance_ratio {:.6}
             # HELP fllm_spec_mean_accepted_length Mean accepted draft tokens per verification step
# TYPE fllm_spec_mean_accepted_length gauge
fllm_spec_mean_accepted_length {:.6}
             # HELP fllm_spec_mean_tokens_per_step Mean tokens produced per verification step (1 = no gain)
# TYPE fllm_spec_mean_tokens_per_step gauge
fllm_spec_mean_tokens_per_step {:.6}
             # HELP fllm_spec_speedup_estimate Estimated decode speedup of speculation over plain decoding
# TYPE fllm_spec_speedup_estimate gauge
fllm_spec_speedup_estimate {:.6}",
            spec.steps,
            spec.proposed,
            spec.accepted,
            spec.acceptance_rate(),
            spec.mean_accepted_length(),
            spec.mean_emitted(),
            spec.speedup_estimate()
        );
        let rate = self.tokens_per_second();
        let _ = writeln!(out, "# HELP fllm_tokens_per_second Generated tokens per second over the last ten seconds\n# TYPE fllm_tokens_per_second gauge\nfllm_tokens_per_second {rate:.6}");
        out.push_str("# HELP fllm_request_errors_total API responses with HTTP error status\n# TYPE fllm_request_errors_total counter\n");
        for (status, e) in self.errors.iter().enumerate().skip(400) {
            let n = e.load(Relaxed);
            if n > 0 {
                let _ = writeln!(out, "fllm_request_errors_total{{status=\"{status}\"}} {n}");
            }
        }
        self.first_token.render(
            "fllm_time_to_first_token_seconds",
            "Inference queue and compute latency until the first generated token",
            "",
            &mut out,
        );
        self.duration.render(
            "fllm_request_duration_seconds",
            "API latency through body completion or client cancellation",
            "",
            &mut out,
        );
        self.queue_time.render(
            "fllm_request_queue_seconds",
            "Time from admission until the scheduler thread accepted the request",
            "",
            &mut out,
        );
        self.e2e.render(
            "fllm_request_e2e_seconds",
            "Time from admission to the last token of requests that finished",
            "",
            &mut out,
        );
        self.inter_token.render(
            "fllm_inter_token_seconds",
            "Time between two consecutive generated tokens of a request",
            "",
            &mut out,
        );
        let _ = writeln!(
            out,
            "# HELP fllm_prompt_tokens_total Prompt tokens of admitted requests\n# TYPE fllm_prompt_tokens_total counter\nfllm_prompt_tokens_total {}\n# HELP fllm_kv_cache_usage_ratio Share of the KV block pool in use\n# TYPE fllm_kv_cache_usage_ratio gauge\nfllm_kv_cache_usage_ratio {:.6}",
            self.prompt_tokens.load(Relaxed),
            self.kv_usage()
        );
        out.push_str("# HELP fllm_requests_finished_total Requests by how they ended\n# TYPE fllm_requests_finished_total counter\n");
        for (reason, index) in FINISH_REASONS {
            let _ = writeln!(
                out,
                "fllm_requests_finished_total{{reason=\"{reason}\"}} {}",
                self.finished[index].load(Relaxed)
            );
        }
        let _ = writeln!(&mut out, "# HELP fllm_kv_resident_hits_total KV-resident window hits (blocks already on the device)\n# TYPE fllm_kv_resident_hits_total counter\nfllm_kv_resident_hits_total {}\n# HELP fllm_kv_resident_misses_total KV-resident window misses (blocks copied from host RAM)\n# TYPE fllm_kv_resident_misses_total counter\nfllm_kv_resident_misses_total {}\n# HELP fllm_kv_resident_bytes_copied_total Bytes copied host to device for KV-resident misses\n# TYPE fllm_kv_resident_bytes_copied_total counter\nfllm_kv_resident_bytes_copied_total {}\n# HELP fllm_kv_resident_evictions_total KV-resident CLOCK evictions\n# TYPE fllm_kv_resident_evictions_total counter\nfllm_kv_resident_evictions_total {}", self.kv_resident_hits.load(Relaxed), self.kv_resident_misses.load(Relaxed), self.kv_resident_bytes.load(Relaxed), self.kv_resident_evictions.load(Relaxed));
        crate::expert_cache::render_metrics(&mut out);
        crate::gpu_expert_cache::render_metrics(&mut out);
        crate::moe_share::render_metrics(&mut out);
        crate::parallel::helper::render_metrics(&mut out);
        #[cfg(feature = "cuda")]
        {
            let t = crate::backend::cuda::moe::ternary_grouped_launches();
            let _ = writeln!(&mut out, "# HELP fllm_moe_grouped_ternary_launches_total Grouped MoE launches over ternary experts (TQ1_0/TQ2_0; the card plan reads this beside the time)
# TYPE fllm_moe_grouped_ternary_launches_total counter
fllm_moe_grouped_ternary_launches_total {t}");
        }
        // The CPU placement of this process: the layout the workers run on, how many there are, and whether they
        // are pinned to cores. Values are escaped for the label syntax; the layout name is short and contains no
        // quotes after the escaping below. The worker count is the real thread count even when unpinned; the
        // layout label is `policy` only for the automatic choice, `threads N` for `--threads N`, `none` before any
        // choice was recorded.
        let (layout, workers, cores, pooled) = cpu_layout_fields();
        let escaped = layout.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
        let _ = writeln!(out, "# HELP fllm_cpu_layout Worker layout chosen for this process (name in the label)\n# TYPE fllm_cpu_layout gauge\nfllm_cpu_layout{{layout=\"{escaped}\"}} 1\n# HELP fllm_cpu_workers Workers of the CPU pools\n# TYPE fllm_cpu_workers gauge\nfllm_cpu_workers {workers}\n# HELP fllm_cpu_pinned 1 when the workers are pinned to cores, 0 when the OS places them\n# TYPE fllm_cpu_pinned gauge\nfllm_cpu_pinned {pooled}\n# HELP fllm_cpu_cores Cores the workers are pinned to, as a core list (empty when unpinned)\n# TYPE fllm_cpu_cores gauge\nfllm_cpu_cores{{cores=\"{cores}\"}} 1");
        out
    }
}

/// `(layout label, worker count, cores, pinned)` for the `fllm_cpu_*` gauges: the recorded placement with
/// cores wins; otherwise the recorded choice names the layout (`threads N` for `--threads N`), or `none`.
fn cpu_layout_fields() -> (String, usize, String, u8) {
    let placement = crate::cpu_placement::current();
    let choice = crate::cpu_threads::current();
    let count = choice.as_ref().map_or(0, |c| c.threads);
    let name = match &choice {
        Some(c) if c.source == "flag" => format!("threads {count}"),
        Some(c) if !c.layout_cores.is_empty() => placement.as_ref().map_or_else(|| "none".to_owned(), |p| p.layout.clone()),
        Some(c) if !c.layout.is_empty() && c.layout != "none" => c.layout.clone(),
        _ => placement.as_ref().map_or_else(|| "none".to_owned(), |p| p.layout.clone()),
    };
    match &placement {
        Some(p) if !p.cores.is_empty() => (p.layout.clone(), p.cores.len(), crate::cpu_topology::format_core_list(&p.cores), 1u8),
        _ => (name, count, "none".to_owned(), 0u8),
    }
}

pub struct Generation {
    metrics: Arc<Metrics>,
    started: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    finished: bool,
    tokens: usize,
    /// Prompt tokens of this request, set by `timings` (the one call every answer path makes).
    prompt_tokens: usize,
    /// Block-diffusion counters (passes, committed tokens), set by the diffusion path.
    pub diffusion_passes: usize,
    pub diffusion_committed: usize,
}
impl Generation {
    /// Count one replayed token without touching any histogram (see `finish_replay`).
    pub fn replayed_token(&mut self) {
        self.tokens += 1;
    }
    pub fn token(&mut self) {
        let now = Instant::now();
        match self.last {
            None => {
                self.metrics
                    .first_token
                    .observe(self.started.elapsed().as_secs_f64());
                self.first = Some(now);
            }
            Some(previous) => self
                .metrics
                .inter_token
                .observe(now.duration_since(previous).as_secs_f64()),
        }
        self.last = Some(now);
        self.tokens += 1;
    }
    /// Record a replayed answer from the output cache (Review 2 point 6): the recent
    /// ring gets its row marked `from_cache`, and nothing else is counted - no
    /// first-token or inter-token histogram, no end-to-end, no finished counter, because
    /// no token was generated. The caller counts the delivered tokens itself.
    pub fn finish_replay(&mut self, reason: &str) {
        if !self.finished {
            self.finished = true;
            let dur = self.started.elapsed().as_secs_f64();
            self.metrics.record_recent(RecentRequest {
                prompt_tokens: self.prompt_tokens,
                generated_tokens: self.tokens,
                ttft_s: None,
                duration_s: dur,
                finish_reason: reason.to_owned(),
                from_cache: true,
            });
        }
    }
    /// Set (or correct) the prompt length after admission; the ring row and `timings` agree.
    pub fn set_prompt(&mut self, prompt_tokens: usize) {
        self.prompt_tokens = prompt_tokens;
    }
    /// The request ended on its own (`stop` or `length`); a request that is dropped before this counts as aborted.
    pub fn finish(&mut self, reason: &str) {
        if !self.finished {
            self.finished = true;
            let slot = if reason == "length" { 1 } else { 0 };
            self.metrics.finished[slot].fetch_add(1, Relaxed);
            let dur = self.started.elapsed().as_secs_f64();
            self.metrics.e2e.observe(dur);
            self.metrics.record_recent(RecentRequest {
                prompt_tokens: self.prompt_tokens,
                generated_tokens: self.tokens,
                ttft_s: self.first.map(|t| t.duration_since(self.started).as_secs_f64()),
                duration_s: dur,
                finish_reason: reason.to_owned(),
                from_cache: false,
            });
        }
    }
    pub fn timings(&mut self, prompt: usize) -> serde_json::Value {
        self.prompt_tokens = prompt;
        let prompt_secs = self
            .first
            .map_or_else(
                || self.started.elapsed(),
                |t| t.duration_since(self.started),
            )
            .as_secs_f64();
        let decode_secs = self.first.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let mut timings = serde_json::json!({"prompt_n":prompt,"prompt_ms":prompt_secs * 1000.0,"prompt_per_second":if prompt_secs > 0.0 { prompt as f64 / prompt_secs } else { 0.0 },"predicted_n":self.tokens,"predicted_ms":decode_secs * 1000.0,"predicted_per_second":if decode_secs > 0.0 { self.tokens.saturating_sub(1) as f64 / decode_secs } else { 0.0 }});
        if self.diffusion_passes > 0 {
            timings["diffusion_passes"] = serde_json::json!(self.diffusion_passes);
            timings["diffusion_committed_tokens"] = serde_json::json!(self.diffusion_committed);
            timings["diffusion_tokens_per_pass"] = serde_json::json!(self.diffusion_committed as f64 / self.diffusion_passes.max(1) as f64);
        }
        timings
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        if !self.finished {
            self.metrics.finished[2].fetch_add(1, Relaxed);
            self.metrics.record_recent(RecentRequest {
                prompt_tokens: self.prompt_tokens,
                generated_tokens: self.tokens,
                ttft_s: self.first.map(|t| t.duration_since(self.started).as_secs_f64()),
                duration_s: self.started.elapsed().as_secs_f64(),
                finish_reason: "abort".to_owned(),
                from_cache: false,
            });
        }
    }
}
pub struct Embedding(Arc<Metrics>);
impl Drop for Embedding {
    fn drop(&mut self) {
        self.0.running.fetch_sub(1, Relaxed);
    }
}
/// One finished request for the monitor's Recent requests card: counters only, never text.
/// It rides out on `GET /v1/telemetry` (`engine.recent_requests`), newest last.
#[derive(Debug, Clone)]
pub struct RecentRequest {
    /// Length of the prompt in tokens.
    pub prompt_tokens: usize,
    /// Tokens the answer produced.
    pub generated_tokens: usize,
    /// Seconds from admission to the first token (`null` when no token came).
    pub ttft_s: Option<f64>,
    /// Seconds from admission to the end of the answer.
    pub duration_s: f64,
    /// `stop`, `length` or `abort` (a dropped or failed stream).
    pub finish_reason: String,
    /// The answer was replayed from the output cache: recorded here so the page can say
    /// "from the cache", and counted in no histogram or finished counter (its first
    /// token is not a generation).
    pub from_cache: bool,
}

struct Lifetime {
    metrics: Arc<Metrics>,
    started: Instant,
}
impl Drop for Lifetime {
    fn drop(&mut self) {
        self.metrics
            .duration
            .observe(self.started.elapsed().as_secs_f64());
    }
}

/// Observe response lifetimes as well as immediate errors; SSE bodies remain streaming.
pub async fn observe(
    State(metrics): State<Arc<Metrics>>,
    request: Request,
    next: Next,
) -> Response {
    if !request.uri().path().starts_with("/v1/")
        && !matches!(
            request.uri().path(),
            "/generate"
                | "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/tokenize"
                | "/detokenize"
        )
    {
        return next.run(request).await;
    }
    metrics.requests.fetch_add(1, Relaxed);
    let lifetime = Lifetime {
        metrics: metrics.clone(),
        started: Instant::now(),
    };
    let response = next.run(request).await;
    let status = response.status().as_u16() as usize;
    if (400..600).contains(&status) {
        metrics.errors[status].fetch_add(1, Relaxed);
    }
    let (parts, mut body) = response.into_parts();
    let stream = async_stream::stream! {
        let _lifetime = lifetime;
        while let Some(frame) = std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await {
            match frame { Ok(frame) => if let Ok(data) = frame.into_data() { yield Ok::<_, axum::Error>(data); }, Err(e) => { yield Err(e); break; } }
        }
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_rate_is_the_last_seconds_not_the_lifetime_total() {
        let m = Metrics::new();
        m.prompt_tokens(185);
        assert!(m.prompt_tokens_per_second() > 0.0, "fresh prompt tokens count in the window");
        // The 10 s window slides past the tokens: an idle server reports 0, not the lifetime total.
        std::thread::sleep(std::time::Duration::from_secs(11));
        assert_eq!(m.prompt_tokens_per_second(), 0.0);
        assert_eq!(m.tokens_per_second(), 0.0);
        assert_eq!(m.prompt_tokens_total(), 185, "the counter itself is untouched");
    }

    #[test]
    fn the_gauge_and_the_generated_rate_are_one_function() {
        let m = Metrics::new();
        for _ in 0..7 {
            m.generated();
        }
        let rendered = m.render();
        let gauge: f64 = rendered
            .lines()
            .find(|l| l.starts_with("fllm_tokens_per_second "))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
            .expect("gauge line");
        assert!((gauge - m.tokens_per_second()).abs() < 1e-6, "gauge {gauge} vs rate {}", m.tokens_per_second());
    }

    #[test]
    fn http_worker_count_follows_the_aux_set_only() {
        // no aux set recorded: keep the tokio default (None = do not cap)
        assert_eq!(crate::server::http_worker_threads(None), None);
        // an aux set of two processors (the pinned --pool-cores case): at most two HTTP workers
        assert_eq!(crate::server::http_worker_threads(Some(&[1, 3])), Some(2));
        assert_eq!(crate::server::http_worker_threads(Some(&[0])), Some(1));
        assert_eq!(crate::server::http_worker_threads(Some(&[])), Some(1));
    }
}
