//! The active health loop of the router: every `health_interval` it asks each backend
//! `GET /health` (one request, short timeout) and records the verdict; while a backend
//! is up it also refreshes the load it reported (`fllm_requests_waiting` /
//! `fllm_requests_running` of its `/metrics`) and the prefix blocks it advertises
//! (`GET /admin/prefix-blocks`), which the routing reads. A backend that stops
//! answering goes down within one interval and comes back the same way.
use std::sync::Arc;
use std::time::Duration;

use super::state::RouterState;

pub fn spawn_health_loop(state: Arc<RouterState>) {
    tokio::spawn(async move {
        loop {
            let config = state.snapshot();
            let backends = state.backends();
            for backend in backends {
                let url = backend.url();
                let client = state.client.clone();
                let blocks = state.blocks.clone();
                let node_key = state.node_key.clone();
                tokio::spawn(async move {
                    let mut health_req = client.get(format!("{url}/health"));
                    if let Some(key) = &node_key {
                        health_req = health_req.bearer_auth(key);
                    }
                    let up = match health_req.timeout(Duration::from_secs(3)).send().await {
                        Ok(reply) => reply.status().is_success(),
                        Err(_) => false,
                    };
                    backend.note_probe(up);
                    if up {
                        let mut metrics_req = client.get(format!("{url}/metrics"));
                        if let Some(key) = &node_key {
                            metrics_req = metrics_req.bearer_auth(key);
                        }
                        if let Ok(reply) = metrics_req.timeout(Duration::from_secs(3)).send().await {
                            if let Ok(text) = reply.text().await {
                                let waiting = metric_value(&text, "fllm_requests_waiting");
                                let running = metric_value(&text, "fllm_requests_running");
                                if let (Some(w), Some(r)) = (waiting, running) {
                                    backend.note_load(w, r);
                                }
                                // places the backend may run at once (its sequence slots)
                                if let Some(places) = metric_value(&text, "fllm_max_sequences") {
                                    backend.note_places(places as usize);
                                }
                            }
                        }
                        let mut models_req = client.get(format!("{url}/v1/models"));
                        if let Some(key) = &node_key {
                            models_req = models_req.bearer_auth(key);
                        }
                        if let Ok(reply) = models_req.timeout(Duration::from_secs(3)).send().await {
                            if reply.status().is_success() {
                                if let Ok(doc) = reply.json::<serde_json::Value>().await {
                                    if let Some(list) = doc["data"].as_array() {
                                        let models: Vec<String> = list.iter().filter_map(|row| row["id"].as_str().map(str::to_owned)).collect();
                                        backend.note_models(models);
                                    }
                                }
                            }
                        }
                        let mut blocks_req = client.get(format!("{url}/admin/prefix-blocks"));
                        if let Some(key) = &node_key {
                            blocks_req = blocks_req.bearer_auth(key);
                        }
                        if let Ok(reply) = blocks_req.timeout(Duration::from_secs(3)).send().await {
                            if reply.status().is_success() {
                                if let Ok(doc) = reply.json::<serde_json::Value>().await {
                                    if let Some(size) = doc["block_size"].as_u64() {
                                        backend.note_block_size(size as usize);
                                    }
                                    if let Some(list) = doc["blocks"].as_array() {
                                        let hashes: Vec<u64> = list.iter().filter_map(serde_json::Value::as_u64).collect();
                                        blocks.store(&url, &hashes);
                                    }
                                }
                            }
                        }
                    }
                });
            }
            tokio::time::sleep(config.health_interval.max(Duration::from_secs(1))).await;
        }
    });
}

/// The value of a plain (label-less) Prometheus gauge in a metrics page:
/// `name VALUE` at the start of a line. A labelled series (`name{...} VALUE`) is not
/// confusion for the bare one, and a longer name sharing the prefix is not either.
pub fn metric_value(text: &str, name: &str) -> Option<f64> {
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix(name) else { continue };
        // the bare series has exactly one space after the name; a label brace or another
        // name character means a different series
        let Some(value) = rest.strip_prefix(' ') else { continue };
        if let Ok(parsed) = value.trim().parse::<f64>() {
            return Some(parsed);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_gauge_is_read_and_a_labelled_series_is_not_confused() {
        let page = "fllm_requests_waiting 3\nfllm_requests_waiting{model=\"x\"} 9\nfllm_requests_running 1.5\n";
        assert_eq!(metric_value(page, "fllm_requests_waiting"), Some(3.0));
        assert_eq!(metric_value(page, "fllm_requests_running"), Some(1.5));
        assert_eq!(metric_value(page, "fllm_missing"), None);
    }
}
