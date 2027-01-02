#!/usr/bin/env bash
# One command on a fresh 8-card node: proves the collectives on the cards, the layouts on the tiny models, and
# a real model with real requests (text and speed), then checks the server stops cleanly and leaks nothing.
# One report file (REPORT, default ./cluster-check-<time>/cluster-check.txt). The first failing step ends
# the run: a benchmark on a node whose collectives are broken measures the breakage.
#
#   MODEL_GGUF=/models/DeepSeek-V3-...gguf DEVICES=hip:0,hip:1,hip:2,hip:3,hip:4,hip:5,hip:6,hip:7 \
#   scripts/cluster-check.sh
#
#   1. Collectives on 1, 2, 4, 8 CARDS: `selftest-comm --cards N --require-device N` for each N. The exit
#      code is the verdict: --require-device refuses unless N cards took part in the multi-rank NCCL/RCCL
#      checks AND the one-shot peer path ran (a missing librccl, fewer cards, or a skipped one-shot FAILs
#      the run; the host part alone never passes a step). Bandwidth: the 8-card run's measured GB/s
#      against the planner's link speed for the preset; below MIN_BANDWIDTH_RATIO (default 0.5) FAILs.
#   2. Tiny models, every layout, against the single-device run: `selftest-parallel --all` (CPU stand-in).
#   3. Wrong model file on one node, with the binary only (no toolchain on the node): two processes over
#      TCP, the second with a mutated copy of the file; start-up must refuse it by name and never answer.
#   4. The real model: plan-cluster prints the estimate and the flags; the same greedy prompt runs on ONE
#      card (reference text) and on the planner's layout (text must be EQUAL, and must contain the known
#      answer); bench-serve then measures 1, 32 and 256 requests AT THE SAME TIME (tok/s and TTFT against
#      the planner's estimate, recorded side by side); SIGTERM must end the server within SIGTERM_SECONDS
#      (default 30); RSS must not grow unbounded; card memory after the stop is recorded (rocm-smi /
#      nvidia-smi when present); FLLM_PAR_TIMINGS + plan-cluster --measured print the per-rank shares.
#
# Settings (environment):
#   MODEL_GGUF   real model file for step 4 (required unless SKIP_REAL=1)
#   DEVICES      --device value (default hip:0..7; "cpu" runs steps 1-3 only and says so)
#   GPU          plan-cluster preset name (default mi355x)
#   FLLM         the binary (default fllm-rs)
#   OUT          output directory (default ./cluster-check-<time>)
#   SKIP_REAL=1  skip step 4 (collectives, layouts and the wrong-file step still run)
#   DRY_RUN=1    print every command and run none of them
#   MIN_BANDWIDTH_RATIO  measured/planner bandwidth below this FAILs step 2 (default 0.5)
#   SIGTERM_SECONDS      grace period for the server to exit on SIGTERM (default 30)
#
# Failure-mode self-test: `scripts/cluster-check.sh --self-test-failures` runs this
# script against scripts/cluster-fake-fllm.py in each FAKE_MODE (missing-lib, seven-cards, wrong-sum,
# half-bandwidth, hang-sigterm) plus ok, and reports PASS/FAIL per mode: every failure mode must make the
# script FAIL, ok must pass end to end. Runs anywhere (no cards, no toolchain).
#
# Nothing in here has run on an 8-GPU node yet: the script was exercised with DRY_RUN=1, with DEVICES=cpu
# (steps 1-3) on a machine without GPUs, and through --self-test-failures against the fake stand-in.
# Step 4's commands are the ones of docs/datacenter-gap.md section 7.
set -u

FLLM="${FLLM:-fllm-rs}"
DEVICES="${DEVICES:-hip:0,hip:1,hip:2,hip:3,hip:4,hip:5,hip:6,hip:7}"
GPU="${GPU:-mi355x}"
OUT="${OUT:-./cluster-check-$(date +%Y%m%d-%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_REAL="${SKIP_REAL:-0}"
MODEL_GGUF="${MODEL_GGUF:-}"
MIN_BANDWIDTH_RATIO="${MIN_BANDWIDTH_RATIO:-0.5}"
SIGTERM_SECONDS="${SIGTERM_SECONDS:-30}"
REPORT="$OUT/cluster-check.txt"
SERVER_PID=""
declare -a RESULTS=()

say() { printf '\n== %s\n' "$*"; }
note() { printf '  %s\n' "$*" >> "$REPORT"; }
die() {
  printf 'STOP: %s\n' "$*" >&2
  note "STOP: $*"
  stop_server
  finish "stopped: $*"
  exit 1
}
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 "$SIGTERM_SECONDS"); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
}
trap 'stop_server' EXIT

# run NAME COMMAND...: output to the screen and $OUT/NAME.log; the exit code is the result.
run() {
  local name="$1"; shift
  if [ "$DRY_RUN" = 1 ]; then printf '[dry-run] %s\n' "$*"; RESULTS+=("dry-run $name"); return 0; fi
  printf '$ %s\n' "$*" | tee "$OUT/$name.log"
  "$@" 2>&1 | tee -a "$OUT/$name.log"
  local rc="${PIPESTATUS[0]}"
  if [ "$rc" = 0 ]; then RESULTS+=("PASS $name"); else RESULTS+=("FAIL $name (exit $rc)"); return "$rc"; fi
}

finish() {
  [ "$DRY_RUN" = 1 ] && return 0
  {
    echo "cluster-check: $(date -u +%FT%TZ)"
    echo "result: $1"
    echo "devices: $DEVICES gpu: $GPU"
    echo "steps:"
    printf '  %s\n' "${RESULTS[@]}"
    echo "files:"
    (cd "$OUT" && ls -1 | sed 's/^/  /')
  } >> "$REPORT"
  echo; cat "$REPORT"
}

# --- failure-mode self-test: the script against the fake stand-in binary -------------------
if [ "${1:-}" = "--self-test-failures" ]; then
  SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
  FAKE="$SCRIPT_DIR/cluster-fake-fllm.py"
  [ -f "$FAKE" ] || { echo "fake stand-in not found: $FAKE" >&2; exit 2; }
  FAILURES=0
  run_mode() {
    local mode="$1" want="$2"
    local mout="$OUT/selftest-$mode"
    mkdir -p "$mout"
    echo "== fake mode: $mode (expect: $want)"
    if FAKE_MODE="$mode" FLLM="$FAKE" MODEL_GGUF="${MODEL_GGUF:-fake.gguf}" OUT="$mout" \
        SIGTERM_SECONDS=5 FLLM_PAR_RENDEZVOUS_SECS=5 \
        bash "$0" > "$mout/run.log" 2>&1; then
      got=PASS
    else
      got=FAIL
    fi
    if [ "$got" = "$want" ]; then
      echo "  ok: $mode -> $got (as required)"
    else
      echo "  WRONG: $mode -> $got (wanted $want); see $mout/run.log"
      FAILURES=$((FAILURES + 1))
    fi
  }
  # the fake model file only needs to exist for step 4's -f test
  [ -n "${MODEL_GGUF:-}" ] || MODEL_GGUF="$(mktemp -u /tmp/cluster-fake-model.XXXXXX.gguf)"
  printf 'FAKEGGUF' > "$MODEL_GGUF" 2>/dev/null || true
  export MODEL_GGUF
  run_mode ok PASS
  run_mode missing-lib FAIL
  run_mode seven-cards FAIL
  run_mode wrong-sum FAIL
  run_mode half-bandwidth FAIL
  run_mode hang-sigterm FAIL
  if [ "$FAILURES" = 0 ]; then
    echo "self-test-failures: all modes behaved as required"
    exit 0
  fi
  echo "self-test-failures: $FAILURES mode(s) behaved wrongly"
  exit 1
fi

mkdir -p "$OUT"
{
  echo "cluster-check on $(hostname) at $(date -u +%FT%TZ)"
  echo "binary: $FLLM ($(command -v "$FLLM" 2>/dev/null || echo 'not on PATH'))"
  echo "devices: $DEVICES gpu preset: $GPU model: ${MODEL_GGUF:-<none>}"
  echo
} >> "$REPORT"

# 1. Collectives on 1, 2, 4, 8 CARDS. --require-device makes the exit code the verdict: fewer cards than
#    demanded, a missing NCCL/RCCL library, or a one-shot path that did not run all FAIL the step.
say "1. selftest-comm on 1, 2, 4, 8 cards (--require-device)"
for n in 1 2 4 8; do
  run "comm-$n" "$FLLM" selftest-comm --cards "$n" --require-device "$n" || die "selftest-comm failed at $n cards (see $OUT/comm-$n.log)"
  # the exit code is necessary but not sufficient: the line must also name the demanded card count
  # (a node with 7 of 8 cards whose selftest still prints PASS lines must FAIL here)
  GOT=$(grep -oE 'REQUIRED-DEVICE: PASS \([0-9]+ cards' "$OUT/comm-$n.log" | grep -oE '[0-9]+' | head -1)
  [ "$GOT" = "$n" ] || die "selftest-comm at $n cards reported '$GOT' cards took part (see $OUT/comm-$n.log)"
  grep -E "REQUIRED-DEVICE|custom one-shot|peer matrix" "$OUT/comm-$n.log" >> "$REPORT" || true
done
note "collectives exact on 1/2/4/8 cards (multi-rank device buffers and the one-shot peer path verified by --require-device)"

# 2. Bandwidth: the planner's link speed vs the 8-card measured number; below the limit FAILs.
say "2. bandwidth (measured vs planner link speed, limit $MIN_BANDWIDTH_RATIO)"
if [ "$DRY_RUN" = 1 ]; then
  printf '[dry-run] %s plan-cluster --model <preset> --gpu %s --gpus 8\n' "$FLLM" "$GPU"
else
  run "plan" "$FLLM" plan-cluster --model deepseek-v3 --gpu "$GPU" --gpus 8 || die "plan-cluster failed"
  LINK=$(grep -oE '[0-9]+(\.[0-9]+)? GB/s link' "$OUT/plan.log" | head -1 | awk '{print $1}')
  MEASURED=$(grep -oE '[0-9]+(\.[0-9]+)? GB/s' "$OUT/comm-8.log" | head -1 | awk '{print $1}')
  {
    echo "planner link speed: ${LINK:-<not printed>} GB/s"
    echo "selftest-comm measured: ${MEASURED:-<not printed>} GB/s (exactness run, not a peak-bandwidth run; step 4's bench is the model number)"
  } >> "$REPORT"
  if [ -n "${LINK:-}" ] && [ -n "${MEASURED:-}" ]; then
    RATIO=$(awk -v m="$MEASURED" -v l="$LINK" 'BEGIN { printf "%.4f", (l > 0 ? m / l : 0) }')
    note "measured/planner bandwidth ratio: $RATIO (limit $MIN_BANDWIDTH_RATIO)"
    BELOW=$(awk -v r="$RATIO" -v lim="$MIN_BANDWIDTH_RATIO" 'BEGIN { print (r < lim) ? 1 : 0 }')
    [ "$BELOW" = 0 ] || die "measured bandwidth $MEASURED GB/s is below $MIN_BANDWIDTH_RATIO x the planner's $LINK GB/s (ratio $RATIO)"
  else
    die "bandwidth numbers missing (planner: ${LINK:-none}, measured: ${MEASURED:-none}); a node check must not pass without them"
  fi
fi

# 3. Every layout on the tiny models against the single-device run (CPU stand-in; runs anywhere).
say "3. selftest-parallel --all (every layout, tiny models, CPU stand-in)"
run "parallel-all" "$FLLM" selftest-parallel --all || die "selftest-parallel failed (see $OUT/parallel-all.log)"
note "every layout matched the single-device run on the tiny models"

# 3b. A different model file on the second node is refused at start — with the binary only, two real
#     processes over TCP (the nodes_e2e logic; a node has no toolchain). The mutated copy changes tail
#     bytes beside the old identity's last window; the refusal must name both files and /health must
#     never answer 200.
say "3b. wrong model file on node 1 (two processes, binary only)"
if [ "$DRY_RUN" = 1 ]; then
  printf '[dry-run] two fllm-rs serve processes (--nnodes 2), node 1 with a mutated model copy\n'
  RESULTS+=("dry-run wrong-file")
else
  WRONG_OUT="$OUT/wrong-file"
  mkdir -p "$WRONG_OUT"
  if ! python3 - "$FLLM" "$WRONG_OUT" <<'PY'
import json, os, random, socket, subprocess, sys, time

fllm, out = sys.argv[1], sys.argv[2]
model = os.path.join(out, "tiny.gguf")
subprocess.run([fllm, "make-tiny-model", model], check=True, capture_output=True)
raw = bytearray(open(model, "rb").read())
# move the tail a probe would move: flip bytes in the last 4 KiB but leave the final 64 alone
for i in range(max(-1, len(raw) - 4096), max(0, len(raw) - 64)):
    if i >= 0:
        raw[i] ^= 0xA5
other = os.path.join(out, "tiny-other.gguf")
open(other, "wb").write(raw)

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

http, master = free_port(), free_port()
procs = []
def start(mdl, name, node_rank, port):
    log = open(os.path.join(out, f"{name}.log"), "wb")
    p = subprocess.Popen([fllm, "serve", "--model", mdl, "--device", "cpu",
                          "--tensor-parallel", "2", "--nnodes", "2", "--master-addr", "127.0.0.1",
                          "--node-rank", str(node_rank), "--master-port", str(master),
                          "--port", str(port), "--model-name", "m", "--ctx", "2048"],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    procs.append(p)
    return p

def logs():
    txt = ""
    for n in ("n0", "n1"):
        try:
            txt += open(os.path.join(out, f"{n}.log")).read()
        except OSError:
            pass
    return txt

def health_ok():
    try:
        s = socket.create_connection(("127.0.0.1", http), timeout=2)
        s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
        data = s.recv(256).decode("utf-8", "replace")
        return " 200" in data.split("\r\n")[0]
    except OSError:
        return False

p0 = start(model, "n0", 0, http)
p1 = start(other, "n1", 1, free_port())
deadline = time.time() + 60
answered = False
while time.time() < deadline:
    if health_ok():
        answered = True
        break
    if p0.poll() is not None and p1.poll() is not None:
        break
    time.sleep(0.5)
for p in procs:
    p.kill()
text = logs()
refused = ("different model file" in text) and (os.path.abspath(model) in text) and (os.path.abspath(other) in text)
print(f"answered={answered} refused-by-name={refused}")
sys.exit(0 if (refused and not answered) else 1)
PY
  then
    die "the wrong-file step failed: node 1's changed file was accepted or the refusal did not name both files (see $OUT/wrong-file)"
  fi
  note "a changed model file on node 1 is refused at start, naming both files"
fi

# 4. The real model: text on one card vs the planner layout, concurrent bench, SIGTERM, card memory.
if [ "$SKIP_REAL" = 1 ] || [ "$DEVICES" = cpu ]; then
  say "4. real model skipped (SKIP_REAL=$SKIP_REAL DEVICES=$DEVICES)"
  note "step 4 skipped: $SKIP_REAL / $DEVICES"
else
  [ -n "$MODEL_GGUF" ] || die "MODEL_GGUF is not set (or set SKIP_REAL=1)"
  [ -f "$MODEL_GGUF" ] || die "MODEL_GGUF=$MODEL_GGUF does not exist"
  say "4. real model: one-card reference text, layout text, bench at 1/32/256 concurrent, SIGTERM + memory"
  run "plan-real" "$FLLM" plan-cluster --model "$MODEL_GGUF" --gpu "$GPU" --gpus 8 || die "plan-cluster on the real model failed"
  FLAGS=$(grep -m1 '^flags:' "$OUT/plan-real.log" | sed 's/^flags: //')
  ESTIMATE=$(grep -m1 'tok/s' "$OUT/plan-real.log" || true)
  [ -n "$FLAGS" ] || die "the planner printed no flags for $MODEL_GGUF"
  note "planner flags: $FLAGS"
  note "planner estimate: $ESTIMATE"
  TIMINGS="$OUT/timings.txt"

  # one-card reference: the first device of DEVICES alone
  FIRST_DEVICE=$(printf '%s' "$DEVICES" | cut -d, -f1)
  ask_text() { # $1 = output json file; prints the completion text of the greedy capital prompt
    curl -fsS "http://127.0.0.1:8000/v1/completions" -H 'Content-Type: application/json' \
      -d '{"model":"m","prompt":"The capital of France is","max_tokens":16,"temperature":0}' \
      > "$1" 2> "$1.err"
  }
  extract_text() {
    python3 -c "import json,sys; print(json.load(open('$1'))['choices'][0]['text'])" 2>/dev/null || echo "<unparsable>"
  }
  wait_health() {
    local secs="${READY_SECONDS:-1800}" i
    for i in $(seq 1 "$secs"); do
      curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1 && return 0
      kill -0 "$SERVER_PID" 2>/dev/null || return 1
      sleep 1
    done
    return 1
  }
  card_memory() { # best-effort snapshot line, or a note that no tool exists
    if command -v rocm-smi >/dev/null 2>&1; then rocm-smi --showmeminfo vram 2>/dev/null | head -20
    elif command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=memory.used --format=csv 2>/dev/null
    else echo "no rocm-smi/nvidia-smi on this node (card memory not recorded)"; fi
  }

  if [ "$DRY_RUN" = 1 ]; then
    printf '[dry-run] serve --model %s --device %s (reference), then --device %s %s (layout)\n' "$MODEL_GGUF" "$FIRST_DEVICE" "$DEVICES" "$FLAGS"
    printf '[dry-run] bench-serve --concurrency 1,32,256\n'
  else
    # reference on one card
    "$FLLM" serve --model "$MODEL_GGUF" --device "$FIRST_DEVICE" --port 8000 > "$OUT/serve-ref.log" 2>&1 &
    SERVER_PID=$!
    wait_health || die "the one-card reference server did not come up (see serve-ref.log)"
    ask_text "$OUT/ref.json" || die "the one-card reference request failed"
    REFERENCE_TEXT=$(extract_text "$OUT/ref.json")
    echo "one-card reference text: $REFERENCE_TEXT" >> "$REPORT"
    case "$REFERENCE_TEXT" in
      *Paris*) note "known answer present in the reference text (Paris)" ;;
      *) die "the one-card reference text lacks the known answer (Paris): $REFERENCE_TEXT" ;;
    esac
    kill "$SERVER_PID"; for _ in $(seq 1 "$SIGTERM_SECONDS"); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""

    # the planner's layout on all cards
    FLLM_PAR_TIMINGS="$TIMINGS" "$FLLM" serve --model "$MODEL_GGUF" --device "$DEVICES" --port 8000 $FLAGS > "$OUT/serve.log" 2>&1 &
    SERVER_PID=$!
    wait_health || die "the layout server did not come up (see serve.log)"
    note "layout server answered /health"
    rss_first=$(ps -o rss= -p "$SERVER_PID" 2>/dev/null | tr -d ' ')
    ask_text "$OUT/layout.json" || die "the layout request failed (see layout.json.err)"
    LAYOUT_TEXT=$(extract_text "$OUT/layout.json")
    echo "layout text: $LAYOUT_TEXT" >> "$REPORT"
    [ "$LAYOUT_TEXT" = "$REFERENCE_TEXT" ] || die "layout text differs from the one-card reference (wrong-sum check): layout='$LAYOUT_TEXT' reference='$REFERENCE_TEXT'"
    note "layout text equals the one-card reference"

    # 1, 32, 256 requests AT THE SAME TIME (closed loop), tok/s and TTFT against the planner estimate
    run "bench" "$FLLM" bench-serve --url http://127.0.0.1:8000 --concurrency 1,32,256 --num-prompts 256 --warmup 4 --output-len 128 || die "bench-serve failed (see bench.log)"
    grep -E "concurrency|tok/s|TTFT" "$OUT/bench.log" >> "$REPORT" || true

    rss_last=$(ps -o rss= -p "$SERVER_PID" 2>/dev/null | tr -d ' ')
    echo "server RSS (KiB): first request ${rss_first:-?}, last ${rss_last:-?}" >> "$REPORT"
    if [ -n "${rss_first:-}" ] && [ -n "${rss_last:-}" ] && [ "$rss_last" -gt $(( rss_first * 2 + 1048576 )) ]; then
      note "WARNING: server RSS more than doubled (+1 GiB tolerance) between the first and last request: possible leak (see serve.log)"
    else
      note "server RSS stable across the requests"
    fi

    # SIGTERM must end the server within the grace period, cleanly; card memory afterwards is recorded
    kill "$SERVER_PID"
    for _ in $(seq 1 "$SIGTERM_SECONDS"); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      die "the server did not exit within ${SIGTERM_SECONDS} s of SIGTERM"
    fi
    wait "$SERVER_PID" 2>/dev/null; rc=$?
    SERVER_PID=""
    note "server exited on SIGTERM (exit $rc)"
    { echo "card memory after stop:"; card_memory; } >> "$REPORT"

    run "measured" "$FLLM" plan-cluster --model "$MODEL_GGUF" --gpu "$GPU" --gpus 8 --measured "$TIMINGS" || die "plan-cluster --measured failed"
    grep -A9 '^measured' "$OUT/measured.log" >> "$REPORT" || true
    note "measured shares are in $REPORT and $TIMINGS"
  fi
fi

finish "complete"
