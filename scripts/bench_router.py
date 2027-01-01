#!/usr/bin/env python3
"""Router overhead with 2,000 genuinely open streams.

The stand-in backends hold each stream open for --stream-seconds (30 s by default),
dripping one SSE event per second, so 2,000 clients really are 2,000 open streams
at once when the measurement starts. Then new short requests are timed direct to a
backend and through the router; the difference is the router's added latency at
that load. The router's own RSS is printed too. Numbers are printed, never stored:
run it on the machine you ship to and keep the output with the change description.

    python3 scripts/bench_router.py --router target/release/fllm-router

Controls: --streams (2000), --backends (4), --stream-seconds (30),
--probe-count (200 timed short requests per side).
"""
import argparse
import http.client
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Backend(BaseHTTPRequestHandler):
    stream_seconds = 30

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b"{}"; self.send_response(200)
        elif self.path == "/metrics":
            body = b"fllm_requests_waiting 0\nfllm_requests_running 0\nfllm_max_sequences 4096\n"; self.send_response(200)
        elif self.path == "/v1/models":
            body = b'{"data":[{"id":"standin"}]}'; self.send_response(200)
        elif self.path == "/admin/prefix-blocks":
            body = b'{"blocks":[],"block_size":16}'; self.send_response(200)
        else:
            body = b"{}"; self.send_response(404)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body_in = self.rfile.read(length) if length else b"{}"
        if self.path == "/v1/chat/completions/render":
            body = b'[[],[{' + b'"prompt":"x","prompt_token_ids":[1,2,3]}' + b"]]"
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        try:
            asked_stream = bool(json.loads(body_in).get("stream"))
        except Exception:
            asked_stream = False
        if asked_stream:
            # hold the stream open: one event per second for stream_seconds
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for _ in range(int(self.stream_seconds)):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
                    self.wfile.flush()
                    time.sleep(1)
                self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True
            return
        body = json.dumps({"choices": [{"message": {"content": "ok"}}],
                           "usage": {"prompt_tokens": 3, "completion_tokens": 1}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


def free_port():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); return port


def open_stream(port, results, index):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        payload = json.dumps({"model": "standin", "stream": True,
                              "messages": [{"role": "user", "content": f"hold {index}"}]})
        conn.request("POST", "/v1/chat/completions", body=payload,
                     headers={"Content-Type": "application/json", "Authorization": "Bearer bench-key"})
        resp = conn.getresponse()
        results[index] = resp.status
        # drain slowly until the backend closes (stream_seconds), in small reads
        while resp.read(1024):
            pass
        conn.close()
    except Exception as error:
        results[index] = f"error: {error}"


def once(port):
    started = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", "/v1/chat/completions",
                 body=json.dumps({"model": "standin", "messages": [{"role": "user", "content": "probe"}]}),
                 headers={"Content-Type": "application/json", "Authorization": "Bearer bench-key"})
    resp = conn.getresponse(); resp.read(); conn.close()
    return (time.perf_counter() - started) * 1000.0


def rss_kib(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return -1


def summary(name, values):
    values = sorted(values)
    if not values:
        print(f"{name}: no samples"); return None
    p50 = statistics.median(values)
    p95 = values[min(len(values) - 1, int(len(values) * 0.95))]
    print(f"{name}: n={len(values)} p50={p50:.2f}ms p95={p95:.2f}ms max={values[-1]:.2f}ms")
    return p50


def raise_fd_limit():
    # 2,000 open streams need more than the shell default of 1024 descriptors
    # (client sockets here, backend sockets there); raise soft to the hard cap.
    # The router child inherits the raised limit through fork/exec.
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = min(hard, max(soft, 65536))
        if want > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except Exception:
        pass


def main():
    raise_fd_limit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=2000)
    ap.add_argument("--backends", type=int, default=4)
    ap.add_argument("--stream-seconds", type=int, default=30)
    ap.add_argument("--probe-count", type=int, default=200)
    ap.add_argument("--router", default="target/release/fllm-router")
    args = ap.parse_args()

    Backend.stream_seconds = args.stream_seconds
    servers, ports = [], []
    for _ in range(args.backends):
        port = free_port()
        server = ThreadingHTTPServer(("127.0.0.1", port), Backend)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server); ports.append(port)

    router_port = free_port()
    backend_args = []
    for port in ports:
        backend_args += ["--backend", f"http://127.0.0.1:{port}"]
    router = subprocess.Popen([args.router, "--listen", f"127.0.0.1:{router_port}",
                               "--api-key", "bench-key", "--queue-capacity", "16384",
                               "--admin-listen", "127.0.0.1:0", *backend_args],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)
        results = [None] * args.streams
        threads = []
        started = time.time()
        for i in range(args.streams):
            # the streams are held by the ROUTER (its backends hold them open);
            # a direct-to-backend stream would measure nothing about the router
            t = threading.Thread(target=open_stream, args=(router_port, results, i), daemon=True)
            t.start(); threads.append(t)
        # wait until the streams are really open (most have a status)
        deadline = time.time() + 60
        while time.time() < deadline:
            opened = sum(1 for r in results if r is not None)
            if opened >= args.streams * 0.95:
                break
            time.sleep(0.5)
        opened = sum(1 for r in results if r == 200)
        print(f"streams open: {opened}/{args.streams} after {time.time() - started:.1f}s "
              f"(each held {args.stream_seconds}s by its backend)")
        # give the router a moment to register them all
        time.sleep(2)
        print(f"router RSS with {args.streams} open streams: {rss_kib(router.pid) / 1024:.1f} MiB")

        direct = [once(ports[0]) for _ in range(args.probe_count)]
        routed = [once(router_port) for _ in range(args.probe_count)]
        p50_direct = summary("direct   ", direct)
        p50_routed = summary("via router", routed)
        if p50_direct is not None and p50_routed is not None:
            print(f"added latency per request (p50): {p50_routed - p50_direct:+.2f} ms "
                  f"at {args.streams} open streams")
        print(f"router RSS at the end: {rss_kib(router.pid) / 1024:.1f} MiB")
        for t in threads:
            t.join(timeout=5)
    finally:
        router.terminate()
        for server in servers:
            server.shutdown()


if __name__ == "__main__":
    main()
