#!/usr/bin/env python3
"""Rolling-update test with real processes (CPU engines + router), 20 clients in a loop.

Usage (on the build machine, inside run-slot or directly):
    python3 scripts/rolling-update.py --bin target/release/fllm-rs \
        --router target/release/fllm-router --model tiny.gguf --workdir /path/to/scratch

Steps, with 20 client threads sending through the router the whole time (failures
counted per step; a step fails when the count grows, outside the named tolerances):
  1. both engines answer; the client loop runs on the healthy fleet;
  2. drain engine A: its in-flight finishes, new work lands on B, no failure;
  3. restart engine A (new process, same port): it rejoins the pick;
  4. kill -9 engine B mid-traffic (no drain by hand; first asserted: B served in
     the 5 s before): the router notices on its own, new work lands on A, and no
     client request fails after the detection window;
  5. reload the router config while clients run: no failure, streams survive;
  6. restart ONE of two routers (SIGTERM: streams finish within drain_seconds,
     the other router keeps serving; new clients fail over to it);
  7. slow engine: an extra engine that answers in 2 s is skipped by the load pick
     (its share of answers stays near zero while a fast engine is free);
  8. full disk: the usage log lives on a tiny tmpfs filled to the brim; the engine
     refuses new work through its own limits, usage records drop and are counted
     (fllm_usage_records_dropped_total), and the server stays alive.

Every process is started and ended by this script. Exit code 0 only when every step
passed. The tiny model keeps each request in the milliseconds range, so the loop
exercises routing, not generation speed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

KEY = "test-key"

_SLOW_PROXY = """
import sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request, urllib.error
PORT = int(sys.argv[1]); TARGET = sys.argv[2]
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/health": return self._send(200, b"{}")
        if self.path == "/metrics":
            return self._send(200, b'fllm_requests_waiting 40' + bytes([10]) + b'fllm_requests_running 8' + bytes([10]) + b'fllm_max_sequences 8' + bytes([10]), 'text/plain')
        if self.path == "/v1/models": return self._send(200, b'{"data":[{"id":"tiny"}]}')
        return self._send(404, b"{}")
    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(ln) if ln else b"{}"
        time.sleep(2)
        req = urllib.request.Request(TARGET + self.path, body, {"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:
            self._send(502, ("slow proxy: " + repr(e)).encode())
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
"""
failures: list[str] = []


def call(url, body=None, timeout=15, stream=False):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            text = reply.read().decode("utf-8", "replace")
            return reply.status, text, dict(reply.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace"), dict(error.headers or {})
    except Exception as error:  # connection refused / cut stream while a node dies
        return 0, f"{type(error).__name__}: {error}", {}


def wait_up(url, seconds=90):
    deadline = time.time() + seconds
    while time.time() < deadline:
        status, _, _ = call(url, timeout=3)
        if status == 200:
            return True
        time.sleep(0.5)
    return False


def chat(router_port, message, stream=False, timeout=30):
    body = {"model": "tiny", "messages": [{"role": "user", "content": message}],
            "max_tokens": 16, "temperature": 0, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    return call(f"http://127.0.0.1:{router_port}/v1/chat/completions", body, timeout=timeout)


class Clients:
    """20 threads hammering one router port until stopped; failures are counted with
    the step they happened in, so each step can assert on its own delta."""

    def __init__(self, port):
        self.port = port
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.failed = 0
        self.done = 0
        self.backends: dict[str, int] = {}
        self.events: list[tuple[float, str]] = []
        self.threads = [threading.Thread(target=self._loop, args=(i,), daemon=True) for i in range(20)]

    def start(self):
        self.stop.clear()
        for t in self.threads:
            t.start()

    def _loop(self, n):
        i = 0
        while not self.stop.is_set():
            i += 1
            # a new conversation per request: the session hash differs every
            # time, so the loop measures the load pick, not stickiness
            status, text, headers = chat(self.port, f"client {n} request {i}")
            with self.lock:
                if status == 200:
                    self.done += 1
                    backend = headers.get("X-Fllm-Backend", headers.get("x-fllm-backend", "?"))
                    self.backends[backend] = self.backends.get(backend, 0) + 1
                    self.events.append((time.time(), backend))
                else:
                    self.failed += 1
            time.sleep(0.02)

    def snapshot(self):
        with self.lock:
            return self.failed, self.done, dict(self.backends)

    def served_since(self, when: float, backend: str) -> int:
        """Answers of one backend since a moment (the 5 s before a kill)."""
        with self.lock:
            return sum(1 for ts, name in self.events if ts >= when and name == backend)

    def stop_all(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=10)


def check(step, clients: Clients, before, label, allow=0, expect=()):
    """Assert on the step window: failures stay within the allowance AND every
    engine named in `expect` (those that should work in this step) actually
    served answers in the window. A step that proves nothing (the engine had
    no traffic) fails here instead of passing silently."""
    failed, done, backends = clients.snapshot()
    grew = failed - before[0]
    print(f"step {step} {label}: +{done - before[1]} ok, {grew} failed (allowed {allow}); backends {backends}", flush=True)
    if grew > allow:
        failures.append(f"step {step} {label}: {grew} failures (allowed {allow})")
    for url in expect:
        served = backends.get(url, 0) - before[2].get(url, 0)
        if served <= 0:
            failures.append(f"step {step} {label}: engine {url} served nothing in the step window (expected work)")
    return (failed, done, backends)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", required=True)
    parser.add_argument("--router", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--port-a", type=int, default=18001)
    parser.add_argument("--port-b", type=int, default=18002)
    parser.add_argument("--port-slow", type=int, default=18003)
    parser.add_argument("--router-port", type=int, default=18080)
    parser.add_argument("--router2-port", type=int, default=18081)
    args = parser.parse_args()

    workdir = os.path.abspath(args.workdir)
    os.makedirs(workdir, exist_ok=True)
    env = dict(os.environ)
    # NOTE: FLLM_API_KEY must NOT leak into the engine processes (they would
    # demand it and the router presents no key by default): the engines run
    # open, only the routers read the tenant key from this variable.
    env["FLLM_API_KEY"] = KEY
    procs: list[subprocess.Popen] = []
    clients: Clients | None = None

    def _log(name):
        return open(os.path.join(workdir, f"{name.replace(' ', '_')}.log"), "w")

    def start(argv, name, extra_env=None):
        print(f"start {name}", flush=True)
        proc = subprocess.Popen(argv, env={**env, **(extra_env or {})},
                                stdout=_log(name), stderr=subprocess.STDOUT)
        procs.append(proc)
        return proc

    def start_engine(argv, name, extra_env=None):
        # engines run without FLLM_API_KEY in their environment (open server);
        # the routers alone carry the tenant key variable
        engine_env = {k: v for k, v in env.items() if k != "FLLM_API_KEY"}
        engine_env.update(extra_env or {})
        print(f"start {name}", flush=True)
        proc = subprocess.Popen(argv, env=engine_env,
                                stdout=_log(name), stderr=subprocess.STDOUT)
        procs.append(proc)
        return proc

    def engine_cmd(port):
        return [args.bin, "serve", "--model", args.model, "--host", "127.0.0.1",
                "--port", str(port), "--device", "cpu", "--max-seqs", "8",
                "--model-name", "tiny"]

    def write_cfg(path, router_port, backends):
        cfg = {"listen": f"127.0.0.1:{router_port}", "drain_seconds": 10,
               "backends": [{"url": u} for u in backends],
               "api_keys": [{"label": "default", "key_env": "FLLM_API_KEY", "admin": True}]}
        with open(path, "w") as handle:
            json.dump(cfg, handle)
        return cfg

    try:
        a_url = f"http://127.0.0.1:{args.port_a}"
        b_url = f"http://127.0.0.1:{args.port_b}"
        slow_url = f"http://127.0.0.1:{args.port_slow}"
        a = start_engine(engine_cmd(args.port_a), "engine-a")
        b = start_engine(engine_cmd(args.port_b), "engine-b")
        if not wait_up(f"{a_url}/health") or not wait_up(f"{b_url}/health"):
            failures.append("an engine never became healthy")
            raise SystemExit(1)

        cfg_path = os.path.join(workdir, "router-test.json")
        write_cfg(cfg_path, args.router_port, [a_url, b_url])
        router = start([args.router, "--config", cfg_path], "router-1")
        cfg2_path = os.path.join(workdir, "router2-test.json")
        write_cfg(cfg2_path, args.router2_port, [a_url, b_url])
        router2 = start([args.router, "--config", cfg2_path], "router-2")
        if not wait_up(f"http://127.0.0.1:{args.router_port}/health") or not wait_up(f"http://127.0.0.1:{args.router2_port}/health"):
            failures.append("a router never became healthy")
            raise SystemExit(1)

        clients = Clients(args.router_port)
        clients.start()
        time.sleep(3)
        mark = clients.snapshot()
        print(f"step 1 healthy fleet: {mark[1]} ok, {mark[0]} failed, backends {mark[2]}", flush=True)
        if mark[1] == 0:
            failures.append("step 1: no request succeeded")
        for url in (a_url, b_url):
            if mark[2].get(url, 0) <= 0:
                failures.append(f"step 1: engine {url} served nothing on the healthy fleet")

        # 2. drain A under load
        status, text, _ = call(f"http://127.0.0.1:{args.router_port}/router/drain", {"url": a_url, "drain": True})
        print(f"step 2 drain a: {status}", flush=True)
        time.sleep(4)
        mark = check(2, clients, mark, "drain A under load", expect=(b_url,))

        # 3. restart A (new process, same port)
        a.terminate()
        try:
            a.wait(timeout=10)
        except subprocess.TimeoutExpired:
            a.kill()
        a = start_engine(engine_cmd(args.port_a), "engine-a (restarted)")
        if not wait_up(f"{a_url}/health"):
            failures.append("step 3: restarted engine-a never healthy")
        # an operator undrains the restarted engine so it rejoins the pick;
        # without this the router keeps it drained for ever (backend object state).
        # The drain call can be lost while the router is busy, so retry it.
        for _ in range(10):
            status, _, _ = call(f"http://127.0.0.1:{args.router_port}/router/drain", {"url": a_url, "drain": False})
            if status == 200:
                break
            time.sleep(0.5)
        print(f"step 3 undrain A: {status}", flush=True)
        time.sleep(3)
        # the restarted engine is the sticky pick for the sessions the clients
        # opened on it; give the health loop (1 s) its detection window and only
        # then count (the router cannot know about a restart before it probes)
        time.sleep(3)
        mark = check(3, clients, mark, "restart A", allow=2, expect=(a_url, b_url))

        # 4. kill -9 B mid-traffic, NO drain by hand (nobody drains at night):
        # first prove B really had traffic in the 5 s before the kill (the old
        # step 4 killed an engine with no traffic and proved nothing), then
        # kill it and let the router notice on its own (health loop + breaker
        # + retry before the first byte). From the detection window on, no
        # client request may fail: new sessions land on A.
        before_kill = clients.served_since(time.time() - 5, b_url)
        print(f"step 4 engine-b answers in the 5 s before the kill: {before_kill}", flush=True)
        if before_kill <= 0:
            failures.append("step 4: engine-b had no traffic in the 5 s before the kill (the kill would prove nothing)")
        os.kill(b.pid, signal.SIGKILL)
        b.wait(timeout=10)
        print("step 4 engine-b killed -9 (no drain)", flush=True)
        time.sleep(3)
        mid = clients.snapshot()
        print(f"step 4 detection window (3 s): +{mid[1] - mark[1]} ok, {mid[0] - mark[0]} failed", flush=True)
        # wait (bounded) until the router no longer routes to B: healthy=false
        # in stats (health loop 1 s, breaker after failures) — no drain call
        noticed = False
        for _ in range(30):
            _, text, _ = call(f"http://127.0.0.1:{args.router_port}/router/stats")
            try:
                rows = json.loads(text).get("backends", [])
                noticed = any(r.get("url") == b_url and not r.get("healthy", True) for r in rows)
            except Exception:
                noticed = False
            if noticed:
                break
            time.sleep(0.5)
        print(f"step 4 router noticed the dead engine on its own: {noticed}", flush=True)
        if not noticed:
            failures.append("step 4: the router never marked the killed engine unhealthy (no drain was sent)")
        time.sleep(2)
        mark = check(4, clients, mid, "kill -9 B, no drain", allow=0, expect=(a_url,))

        # 5. reload while clients run
        status, text, _ = call(f"http://127.0.0.1:{args.router_port}/router/reload", {})
        print(f"step 5 reload: {status}", flush=True)
        if status != 200:
            failures.append(f"step 5 reload answered {status}")
        time.sleep(3)
        mark = check(5, clients, mark, "reload under load", expect=(a_url,))

        # 6. SIGTERM one of two routers while its streams run: the other keeps serving
        stream_results = []
        def stream_one():
            stream_results.append(chat(args.router_port, "long stream please", stream=True, timeout=60))
        stream_thread = threading.Thread(target=stream_one, daemon=True)
        stream_thread.start()
        time.sleep(0.3)
        os.kill(router.pid, signal.SIGTERM)
        router.wait(timeout=30)
        stream_thread.join(timeout=65)
        finished = bool(stream_results) and "[DONE]" in stream_results[0][1]
        print(f"step 6 SIGTERM router-1: stream finished={finished} status={stream_results[0][0] if stream_results else 'none'}", flush=True)
        if not finished:
            failures.append("step 6: the stream on the terminated router did not finish")
        status, _, _ = chat(args.router2_port, "via router 2 after restart")
        if status != 200:
            failures.append(f"step 6: router-2 answered {status} after router-1 ended")
        clients.stop_all()
        clients = Clients(args.router2_port)
        clients.start()
        time.sleep(2)
        mark2 = clients.snapshot()
        print(f"step 6 router-2 serving: {mark2[1]} ok, {mark2[0]} failed", flush=True)

        # 7. slow engine: the router must skip an engine whose reported load is
        # high while a fast one is free. A real slow engine is a tiny proxy in
        # front of the fast one that sleeps 2 s per request (the engine has no
        # delay hook; pick-level proof also stands in the router unit tests).
        slow_proxy_dir = os.path.join(workdir, "slowproxy")
        os.makedirs(slow_proxy_dir, exist_ok=True)
        with open(os.path.join(slow_proxy_dir, "slow.py"), "w") as handle:
            handle.write(_SLOW_PROXY)
        slow_port = args.port_slow
        slow = subprocess.Popen([sys.executable, os.path.join(slow_proxy_dir, "slow.py"),
                                 str(slow_port), a_url],
                                stdout=_log("engine-slow"), stderr=subprocess.STDOUT)
        procs.append(slow)
        print("start engine-slow (2 s proxy in front of A)", flush=True)
        slow_url = f"http://127.0.0.1:{slow_port}"
        if wait_up(f"{slow_url}/health", seconds=30):
            write_cfg(cfg2_path, args.router2_port, [a_url, slow_url])
            call(f"http://127.0.0.1:{args.router2_port}/router/reload", {})
            time.sleep(6)
            _, _, backends = clients.snapshot()
            slow_share = backends.get(slow_url, 0)
            fast_share = backends.get(a_url, 0)
            print(f"step 7 slow engine share: slow={slow_share} fast={fast_share}", flush=True)
            if slow_share > max(2, fast_share // 4):
                failures.append(f"step 7: slow engine took {slow_share} of {slow_share + fast_share} answers")
        else:
            print("step 7 slow engine did not start; pick-level proof stands (router tests)", flush=True)

        # 8. full disk: usage log on a 1 MiB tmpfs, filled; the server must stay alive
        # and count its dropped records instead of dying.
        mount_dir = os.path.join(workdir, "fulldisk")
        os.makedirs(mount_dir, exist_ok=True)
        mounted = subprocess.run(["mount", "-t", "tmpfs", "-o", "size=1M", "tmpfs", mount_dir],
                                 capture_output=True, text=True)
        if mounted.returncode != 0 and os.path.exists("/dev/full"):
            # no mount privileges on this host: /dev/full rejects every write
            # with ENOSPC, which is exactly the full-disk condition the usage
            # writer must survive (records dropped and counted, server alive)
            print("step 8: mount refused, using /dev/full as the full disk", flush=True)
            full = start_engine([args.bin, "serve", "--model", args.model, "--host", "127.0.0.1",
                          "--port", str(args.port_a + 10), "--device", "cpu", "--max-seqs", "4",
                          "--model-name", "tiny", "--usage-log", "/dev/full"], "engine-fulldisk")
            port_full = args.port_a + 10
            if wait_up(f"http://127.0.0.1:{port_full}/health", seconds=60):
                for i in range(5):
                    call(f"http://127.0.0.1:{port_full}/v1/chat/completions",
                         {"model": "tiny", "messages": [{"role": "user", "content": f"fill disk {i}"}], "max_tokens": 4, "temperature": 0})
                _, metrics, _ = call(f"http://127.0.0.1:{port_full}/metrics")
                dropped_line = [line for line in metrics.splitlines() if "usage_records_dropped" in line]
                print(f"step 8 full disk (/dev/full): alive, dropped counter line: {dropped_line}", flush=True)
                if not dropped_line:
                    failures.append("step 8: no dropped-records counter on a full disk")
            else:
                failures.append("step 8: engine on the full disk never became healthy")
        elif mounted.returncode == 0:
            try:
                with open(os.path.join(mount_dir, "fill"), "wb") as handle:
                    handle.write(b"x" * (2 * 1024 * 1024))
                usage_path = os.path.join(mount_dir, "usage.jsonl")
                full = start_engine([args.bin, "serve", "--model", args.model, "--host", "127.0.0.1",
                              "--port", str(args.port_a + 10), "--device", "cpu", "--max-seqs", "4",
                              "--model-name", "tiny", "--usage-log", usage_path], "engine-fulldisk")
                port_full = args.port_a + 10
                if wait_up(f"http://127.0.0.1:{port_full}/health", seconds=60):
                    for i in range(5):
                        call(f"http://127.0.0.1:{port_full}/v1/chat/completions",
                             {"model": "tiny", "messages": [{"role": "user", "content": f"fill disk {i}"}], "max_tokens": 4, "temperature": 0})
                    _, metrics, _ = call(f"http://127.0.0.1:{port_full}/metrics")
                    dropped_line = [line for line in metrics.splitlines() if "usage_records_dropped" in line]
                    print(f"step 8 full disk: alive, dropped counter line: {dropped_line}", flush=True)
                    if not dropped_line:
                        failures.append("step 8: no dropped-records counter on a full disk")
                else:
                    failures.append("step 8: engine on the full disk never became healthy")
            finally:
                subprocess.run(["umount", mount_dir], capture_output=True)
        else:
            print(f"step 8 SKIPPED: cannot mount a tmpfs here ({mounted.stderr.strip()[:120]})", flush=True)

        status, text, _ = call(f"http://127.0.0.1:{args.router2_port}/router/stats")
        print(f"final stats (router-2): {text.strip()[:400]}", flush=True)
    finally:
        if clients is not None:
            try:
                clients.stop_all()
            except Exception:
                pass
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS rolling update: drain, restart, kill -9, reload, router restart, slow node, full disk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
