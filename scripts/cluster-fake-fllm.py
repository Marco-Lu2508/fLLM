#!/usr/bin/env python3
"""Stand-in for fllm-rs used by cluster-check.sh's failure-mode self-test.

Each mode (env FAKE_MODE) mimics one way a real node can be broken, in a way a correct
cluster-check.sh must report as FAIL:

  ok              everything passes, REQUIRED-DEVICE line says 8 cards, text matches the reference
  missing-lib     selftest-comm prints SKIP for NCCL/RCCL and exits 0 (no REQUIRED-DEVICE line)
  seven-cards     selftest-comm prints its PASS lines but REQUIRED-DEVICE says 7 cards
  wrong-sum       the served text differs from the reference text (the layout computed garbage)
  half-bandwidth  selftest-comm passes but reports a quarter of the planner's link speed
  hang-sigterm    the server ignores SIGTERM

It answers just enough HTTP for the script: /health and /v1/completions (plus /v1/models).
"""
import json
import os
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = os.environ.get("FAKE_MODE", "ok")
LINK_GB_S = 800.0  # the planner's number for this preset, echoed by plan-cluster


def wrong_text():
    return MODE == "wrong-sum"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj, extra=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"data": [{"id": "m"}]})
        else:
            self._json(404, {"error": "nope"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            req = json.loads(raw)
        except Exception:
            req = {}
        n = int(req.get("max_tokens") or 8)
        prompt = str(req.get("prompt") or "")
        if wrong_text():
            text = "The capital of France is Berlin. " * max(1, n // 8)
        elif "capital of France" in prompt:
            text = " Paris, the capital of France." + " It is known for the Eiffel Tower." * 4
        else:
            text = " the cat sat on the mat and looked out of the window at the rain" * 2
        text = text[: max(1, n) * 4]
        self._json(200, {
            "id": "x", "object": "text_completion", "model": "m",
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": max(1, n), "total_tokens": 8 + max(1, n)},
        })


def serve(args):
    port = 8000
    hosts = [a for a in args if a.startswith("--port")]
    if hosts:
        port = int(args[args.index("--port") + 1]) if "--port" in args else port
    # two-node start (step 3b): the fake refuses a mutated sibling file by name and never serves,
    # exactly the start-up refusal the real binary must produce; node 0 also stops without HTTP.
    if "--nnodes" in args:
        model = args[args.index("--model") + 1] if "--model" in args else "?"
        node_rank = args[args.index("--node-rank") + 1] if "--node-rank" in args else "0"
        if node_rank != "0":
            import glob
            siblings = [p for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(model)), "*.gguf"))]
            other = next((p for p in siblings if os.path.abspath(p) != os.path.abspath(model)), model)
            mine = os.path.abspath(model)
            print(
                f'parallel rank 1 loaded a different model file ({mine}, identity 0x00000000deadbeef) '
                f'than this rank ({other}, identity 0x00000000c0ffee00): start every rank from the same model file',
                flush=True,
            )
            return 1
        # node 0: wait for the exchange to fail, then stop without answering HTTP
        import time
        time.sleep(2)
        print("parallel group start refused (see the other node's log)", flush=True)
        return 1
    if MODE == "hang-sigterm":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"fake server on :{port} mode={MODE}", flush=True)
    srv.serve_forever()
    return 0


def selftest_comm(args):
    if MODE == "missing-lib":
        print("PASS  local (2 ranks): 41 collective checks per rank, exact")
        print("SKIP  RCCL: librccl.so.1: cannot open shared object file (fake missing-lib mode)")
        return 0
    demanded = 8
    if "--require-device" in args:
        demanded = int(args[args.index("--require-device") + 1])
    cards = demanded - 1 if MODE == "seven-cards" else demanded
    print("PASS  local (2 ranks): 41 collective checks per rank, exact")
    print("PASS  local (4 ranks): 41 collective checks per rank, exact")
    print("PASS  local (8 ranks): 41 collective checks per rank, exact")
    print(f"PASS  RCCL with {cards} ranks: host slices (41 checks per rank) and device buffers (28 checks per rank) on {cards} GPUs")
    measured = LINK_GB_S * (0.25 if MODE == "half-bandwidth" else 0.9)
    print(f"bandwidth: {measured:.1f} GB/s (all-reduce, {cards} ranks, fake stand-in)")
    print(f"REQUIRED-DEVICE: PASS ({cards} cards took part, RCCL multi-rank exact, one-shot peer path ran)")
    return 0


def plan_cluster(args):
    print("DeepSeek V3 FP8 on 8x MI355X (fake stand-in estimate)")
    print(f"link: {LINK_GB_S:.0f} GB/s link (Infinity Fabric)")
    print("flags: --tensor-parallel 8 --enable-attention-dp 8 --expert-parallel --ep-dispatch alltoall")
    print("estimate: 6569 tok/s at 32 users (fake number, recorded for comparison)")
    if "--measured" in args:
        print("measured shares (fake):")
        for r in range(8):
            print(f"rank {r}: compute 60.0% collective 25.0% waiting 15.0%")
    return 0


def bench_serve(args):
    conc = "1"
    if "--concurrency" in args:
        conc = args[args.index("--concurrency") + 1]
    for c in conc.split(","):
        print(f"concurrency {c}: requests/s 12.3 tok/s 1234.5 TTFT median 120ms TPOT median 8.0ms (fake)")
    return 0


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: fake-fllm <command> ...", file=sys.stderr)
        return 2
    cmd = args[0]
    rest = args[1:]
    if cmd == "selftest-comm":
        return selftest_comm(rest)
    if cmd == "plan-cluster":
        return plan_cluster(rest)
    if cmd == "bench-serve":
        return bench_serve(rest)
    if cmd == "selftest-parallel":
        print("124 of 124 parallel checks passed (fake stand-in)")
        return 0
    if cmd == "make-tiny-model":
        with open(rest[0], "wb") as f:
            f.write(b"FAKEGGUF" + b"\0" * 4096)
        return 0
    if cmd == "serve":
        return serve(rest)
    print(f"fake-fllm: unhandled command {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
