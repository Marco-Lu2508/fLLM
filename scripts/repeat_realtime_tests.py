#!/usr/bin/env python3
"""Repeat the realtime engine tests N times (quiet and under load).

Usage: python3 scripts/repeat_realtime_tests.py [N] [mode]

  mode quiet: nothing else running.
  mode load:  also saturate the CPU with `load` busy workers while the
              tests run (the point is that they still pass, slower).

Each repetition runs the five route tests plus the audio-crate realtime
tests through cargo-slot and records pass/fail. Exit non-zero on any
failure. This is a harness script: it wraps cargo-slot, it does not
replace it (never call cargo directly).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_once(load_workers: int) -> tuple[bool, str]:
    procs = []
    if load_workers:
        for _ in range(load_workers):
            procs.append(subprocess.Popen(
                [sys.executable, "-c", "x=0\nwhile True: x+=1"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ))
    try:
        env = dict(os.environ, FLLM_WHERE="far")
        started = time.time()
        r = subprocess.run(
            ["/opt/data/cache/scratch/wave/cargo-slot", "test", "-p", "fllm-engine",
             "--lib", "--", "realtime_tests"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200,
        )
        tail = r.stdout[-2000:] + r.stderr[-2000:]
        return r.returncode == 0, f"{time.time() - started:.1f}s\n{tail}"
    finally:
        for p in procs:
            p.terminate()


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    mode = sys.argv[2] if len(sys.argv) > 2 else "quiet"
    workers = (os.cpu_count() or 4) if mode == "load" else 0
    failures = 0
    for i in range(1, n + 1):
        ok, detail = run_once(workers)
        print(f"[{i}/{n}] {'ok' if ok else 'FAIL'}  ({mode})", flush=True)
        if not ok:
            failures += 1
            print(detail)
    print(f"done: {n - failures}/{n} passed ({mode})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
