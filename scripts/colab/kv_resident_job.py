# Colab job: host-resident KV (--kv-resident) on a real card (T4, 16 GB).
# Works in /content/job, logs to job.log, packs out.tgz, last line ALLDONE.
# Like card-moe/job.py: build once, then per-case alternating runs against
# two references (offloaded layers at the same context, complete KV on the
# card), with the resident counters read from /metrics per run.
#
# Model: mistralai/Mistral-7B-Instruct-v0.1 — every one of the 32 layers is
# sliding-window (config.json: sliding_window=4096, no layer_types pattern;
# checked when this job was written). That is the family resident mode
# accepts today. Mixed models (Gemma-3: sliding_window_pattern=6) and the
# sparse-indexer families are refused by the decoder and are NOT run here.
#
# Cases: prompts of 200, 6000 and 30000 tokens; 256 output tokens; window
# sizes auto (must stay off until a card gain is proven), the provable
# minimum, and 4x the minimum. Three alternating runs per case against
# (a) --kv-resident off with offloaded layers at the same context and
# (b) the complete KV on the card: equal greedy text and equal logprobs
# over the first 32 tokens. The kvenc encoder selftest group runs first
# (device encoder bytes == CPU encoder bytes, exactly, per KV format).
#
# Qwen3.8-Flash-Next is not run: no published file of it fits a T4 with
# 50 GB of RAM (the family is ~80B-class MoE; even q4_0 weights alone exceed
# the T4's 16 GB of VRAM), and its resident path is refused until a card
# has run it.
import json, os, shutil, subprocess, tarfile, time, traceback, urllib.request

JOB = "/content/job"; OUT = f"{JOB}/out"; SRC = f"{JOB}/src"; BIN = f"{SRC}/target/release/fllm-rs"; PORT = 18098
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{JOB}/job.log", "w", buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG)
def sh(cmd, name, timeout=5400, env=None):
    t = time.time()
    with open(f"{OUT}/{name}.log", "w") as f:
        try: rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout, env={**os.environ, **(env or {})}).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    log(name, "rc", rc, f"{time.time()-t:.0f}s"); return rc
def tail(name, pat=None, n=12):
    t = open(f"{OUT}/{name}.log", errors="replace").read().splitlines()
    if pat: t = [l for l in t if any(p in l for p in pat)]
    for l in t[-n:]: log("  |", l[:400])
def smi():
    return subprocess.run("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
def vram_used_mb():
    try: return int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip())
    except Exception: return -1

REPO = "mistralai/Mistral-7B-Instruct-v0.1"
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
         "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
CTX = 32768
BLOCK = 16                       # engine block size for this model (server converts the window to blocks)
MIN_WINDOW_TOKENS = (4096 // BLOCK + 1 + 2) * BLOCK   # one row: sliding read set + written guard
OUT_TOKENS = 256
PROMPT_TOKENS = [200, 6000, 30000]
SEED_TEXT = ("The history of the steam engine stretches from the aeolipile of antiquity through "
             "the pumping engines of the eighteenth century to the turbines of the twentieth. "
             "Each generation of engineers solved a practical problem: how to contain pressure, "
             "how to seal a moving piston, how to govern speed without wasting steam. "
             "By the time the locomotive crossed continents, the engine had reshaped coal mining, "
             "textile mills, shipping, and the very geography of cities built around its rhythm. ")

RESULT = {}

def server(model, name, args, env=None):
    f = open(f"{OUT}/server-{name}.log", "w")
    p = subprocess.Popen([BIN, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(PORT),
                          "--ctx", str(CTX), "--max-seqs", "1"] + args,
                         stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, **(env or {})})
    for _ in range(600):
        if p.poll() is not None: raise RuntimeError(f"server {name} ended: " + open(f"{OUT}/server-{name}.log").read()[-1500:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read(); return p
        except OSError: time.sleep(2)
    p.kill(); raise RuntimeError(f"server {name} not ready")
def stop(p):
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill(); p.wait()

def make_prompt(n_tokens_target):
    chars = n_tokens_target * 4
    text = (SEED_TEXT * (chars // len(SEED_TEXT) + 1))[:chars]
    return "[INST] " + text + "\nWrite a summary of the history of the steam engine. [/INST]"

def metrics():
    m = {}
    try:
        for l in urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30).read().decode().splitlines():
            if l.startswith("fllm_kv_resident_") and " " in l:
                k, v = l.rsplit(" ", 1); m[k] = v
    except Exception:
        pass
    return m

def ask(prompt, n):
    mid = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=30))["data"][0]["id"]
    b = {"model": mid, "prompt": prompt, "temperature": 0, "max_tokens": n, "logprobs": 1, "ignore_eos": True}
    before = metrics()
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", json.dumps(b).encode(),
                                {"Content-Type": "application/json"}), timeout=1800))
    dt = time.time() - t
    after = metrics()
    c = r["choices"][0]; lp = c["logprobs"]; usage = r.get("usage", {})
    def delta(key):
        try: return float(after.get(key, 0)) - float(before.get(key, 0))
        except Exception: return 0.0
    return {"s": dt, "n": usage.get("completion_tokens", n), "prompt_tokens": usage.get("prompt_tokens", -1),
            "vram_mb": vram_used_mb(), "text": c["text"], "tokens": lp["tokens"], "lps": lp["token_logprobs"],
            "kvres": {"hits": delta("fllm_kv_resident_hits_total"), "misses": delta("fllm_kv_resident_misses_total"),
                      "bytes": delta("fllm_kv_resident_bytes_copied_total"), "evictions": delta("fllm_kv_resident_evictions_total")}}

def first32_diff(a, b):
    n = min(32, len(a["tokens"]), len(b["tokens"]))
    maxd = 0.0; same = True
    for i in range(n):
        if a["tokens"][i] != b["tokens"][i]: same = False; break
        pa, pb = a["lps"][i], b["lps"][i]
        if pa is not None and pb is not None: maxd = max(maxd, abs(pa - pb))
    return same, maxd

WINDOWS = [("auto", ["--kv-resident", "auto"]), ("min", ["--kv-resident", str(MIN_WINDOW_TOKENS)]),
           ("min4x", ["--kv-resident", str(4 * MIN_WINDOW_TOKENS)])]

def check(tag, outtype):
    model = f"{JOB}/{tag}.gguf"
    if sh(f"{BIN} convert {JOB}/ckpt {model} --outtype {outtype} --overwrite", f"convert-{tag}"):
        tail(f"convert-{tag}"); RESULT[tag] = "FAIL convert"; return
    log(tag, f"{os.path.getsize(model)/1e9:.2f} GB")
    bad = []
    try:
        p = server(model, f"{tag}-complete", ["--kv-resident", "off"])
        try: complete = {n: ask(make_prompt(n), OUT_TOKENS) for n in PROMPT_TOKENS}
        finally: stop(p); time.sleep(3)
        p = server(model, f"{tag}-offloaded", ["--kv-resident", "off", "--gpu-layers", "auto"])
        try: offloaded = {n: ask(make_prompt(n), OUT_TOKENS) for n in PROMPT_TOKENS}
        finally: stop(p); time.sleep(3)
        for wname, wargs in WINDOWS:
            for run in range(3):
                p = server(model, f"{tag}-{wname}-{run}", wargs)
                try:
                    for n in PROMPT_TOKENS:
                        r = ask(make_prompt(n), OUT_TOKENS)
                        ref = complete[n]
                        same, maxd = first32_diff(r, ref)
                        log(tag, wname, f"run{run}", f"prompt~{n}tok(actual {r['prompt_tokens']})",
                            f"elapsed {r['s']:.1f}s all_tok_s {r['n']/max(r['s'],1e-9):.1f} vram {r['vram_mb']}MiB",
                            f"misses {r['kvres']['misses']:.0f} bytes {r['kvres']['bytes']:.0f} evict {r['kvres']['evictions']:.0f}",
                            f"text32={'same' if same else 'DIFF'} maxlp32 {maxd:.5f}",
                            f"complete_all_tok_s {ref['n']/max(ref['s'],1e-9):.1f} offloaded_all_tok_s {offloaded[n]['n']/max(offloaded[n]['s'],1e-9):.1f}")
                        if not same: bad.append(f"{wname} prompt{n} run{run}: text differs in first 32 tokens")
                        if maxd > 1e-4: bad.append(f"{wname} prompt{n} run{run}: logprob diff {maxd:.5f} > 1e-4")
                        if wname != "auto" and n >= 6000 and r["kvres"]["misses"] <= 0:
                            bad.append(f"{wname} prompt{n} run{run}: no misses counted (window never exercised)")
                finally: stop(p); time.sleep(3)
        p = server(model, f"{tag}-auto-check", ["--kv-resident", "auto"])
        try:
            r = ask(make_prompt(6000), 32)
            if r["kvres"]["misses"] > 0 or r["kvres"]["bytes"] > 0:
                bad.append(f"auto engaged (misses {r['kvres']['misses']}, bytes {r['kvres']['bytes']})")
            log(tag, "auto-check misses", r["kvres"]["misses"], "bytes", r["kvres"]["bytes"])
        finally: stop(p); time.sleep(3)
    except Exception as e:
        log(tag, "ERROR", repr(e)[:900]); bad.append(repr(e)[:200])
    RESULT[tag] = "PASS" if not bad else "FAIL " + "; ".join(bad[:6]); log("VERDICT", tag, RESULT[tag])
    os.remove(model)

try:
    log(smi(), "| cores", os.cpu_count(), "|", subprocess.run("free -g | sed -n 2p; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout.replace("\n", " | "))
    for _ in range(120):
        if os.path.exists(f"{JOB}/src.ok"): break
        time.sleep(5)
    want, got = open(f"{JOB}/src.ok").read().split()[0], subprocess.run(["sha256sum", f"{JOB}/src.tgz"], capture_output=True, text=True).stdout.split()[0]
    assert want == got, "source archive damaged"
    tarfile.open(f"{JOB}/src.tgz").extractall(JOB)
    os.makedirs(f"{JOB}/ckpt", exist_ok=True)
    dl = subprocess.Popen(["bash", "-c", "set -e; cd %s/ckpt; for f in %s; do curl -sSfL --retry 5 -o $f https://huggingface.co/%s/resolve/main/$f; done" % (JOB, " ".join(FILES), REPO)],
                          stdout=open(f"{OUT}/download.log", "w"), stderr=subprocess.STDOUT)
    rc = sh(f"""set -e
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; . $HOME/.cargo/env; cd {SRC}
[ -d third_party/cutlass/include ] || git clone -q --depth 1 -b v4.8.0 https://github.com/NVIDIA/cutlass third_party/cutlass || true
FLLM_CUDA_ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .) cargo build --release --locked -p fllm-engine --features rust-gpu,cuda --bin fllm-rs""", "build")
    if rc: tail("build", n=30); raise RuntimeError("build failed")
    rc = sh(f"{BIN} selftest-gpu --device cuda --only kvenc", "selftest-kvenc", 1800); tail("selftest-kvenc", ["kv_encode", "FAIL"])
    RESULT["kvenc"] = "PASS" if rc == 0 and "FAIL" not in open(f"{OUT}/selftest-kvenc.log").read() else "FAIL"
    log("download rc", dl.wait()); tail("download")
    check("q8_0", "q8_0")
except Exception: log("ERROR", traceback.format_exc()[-1500:])
finally:
    log("RESULT", json.dumps(RESULT)); shutil.copy(f"{JOB}/job.log", f"{OUT}/job.log")
    with tarfile.open(f"{JOB}/out.tgz", "w:gz") as t: t.add(OUT, "out")
    log("ALLDONE")
