# Colab job: GLiNER2 extraction parity and speed on CPU, and the card refusal.
# The reviewer runs this on a T4/L4: extraction models run on the CPU in this
# build (set_device refuses cuda/hip with a clear sentence); this job proves
# the refusal and measures CPU parity/speed against the gliner2 package.
# Works in /content/job, logs to job.log, packs out.tgz, last line ALLDONE.
import json, os, subprocess, tarfile, time, urllib.request
JOB = "/content/job"; OUT = f"{JOB}/out"; SRC = f"{JOB}/src"
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{JOB}/job.log", "w", buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG)
def sh(cmd, name, timeout=3600):
    t = time.time()
    with open(f"{OUT}/{name}.log", "w") as f:
        try: rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout, env=os.environ.copy()).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    log(name, "rc", rc, f"{time.time()-t:.0f}s"); return rc
BIN = f"{SRC}/target/release/fllm-rs"
RESULT = {}
def server(model, name, args, port=18099):
    f = open(f"{OUT}/server-{name}.log", "w")
    p = subprocess.Popen([BIN, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(port)] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=os.environ.copy())
    for _ in range(300):
        if p.poll() is not None: raise RuntimeError(open(f"{OUT}/server-{name}.log").read()[-2000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read(); return p
        except OSError: time.sleep(2)
    p.kill(); raise RuntimeError("server not ready")
def stop(p):
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
for tag, mid in (("base", "fastino/gliner2-base-v1"), ("decide", "fastino/GLiNER2.5-Decide")):
    snap = subprocess.run(["bash", "-c", f"ls -d ~/.cache/huggingface/hub/models--fastino--{mid.split('/')[1]}/snapshots/* 2>/dev/null | head -1"], capture_output=True, text=True).stdout.strip()
    if not snap:
        log(tag, "snapshot missing, huggingface-cli download"); continue
    # cuda refusal: server must still come up on CPU with a clear log line.
    try:
        p = server(snap, f"{tag}-cuda", ["--device", "cuda", "--port", "18099"])
        try: log(tag, "cuda-device server up (CPU fallback)", open(f"{OUT}/server-{tag}-cuda.log").read()[-500:].replace(chr(10), " | "))
        finally: stop(p)
    except Exception as e: log(tag, "cuda-device ERROR", repr(e)[:500])
    p = server(snap, f"{tag}-cpu", ["--device", "cpu", "--port", "18099"])
    try:
        rc = sh(f"python3 {SRC}/scripts/gliner2_parity.py --model {mid} --url http://127.0.0.1:18099", f"parity-{tag}")
        RESULT[tag] = rc
        log(tag, "parity rc", rc, open(f"{OUT}/parity-{tag}.log").read().splitlines()[-1] if os.path.getsize(f"{OUT}/parity-{tag}.log") else "")
    finally: stop(p)
log("RESULT", RESULT)
with tarfile.open(f"{JOB}/out.tgz", "w:gz") as tar: tar.add(OUT, arcname="out")
log("ALLDONE")
