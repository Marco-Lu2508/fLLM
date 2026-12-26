# Colab job: block diffusion on a real card (T4/L4). Works in /content/job, logs to job.log,
# packs out.tgz, last line ALLDONE. The fLLM source arrives as src.tgz beside this file
# (sha256 in src.ok); diffusion_lm_reference.json in it carries the 12 SDAR prompts with the FP32
# reference tokens, texts and traces. A reply that does not parse is an ERROR line in the
# results and never counts as passed.
#
# What runs:
# 1. selftest-gpu (attention with the visible-length cases, sampling with argmax_prob) on the card.
# 2. SDAR-1.7B in diffusion mode against the reference file (text equal, trace equal, passes).
# 3. Nemotron-Labs-Diffusion-3B in all three modes against the official modeling code
#    (trust_remote_code): the first different token, near ties apart, and the number of passes;
#    self-speculation also against our own autoregressive answer.
# 4. Passes and tokens/second for diffusion and for plain one-token-per-pass decoding
#    of the same-shape Qwen3-1.7B (the ordinary model of the same size, on the same card),
#    beside the calculated floor per pass.
import json, os, re, shutil, subprocess, sys, tarfile, time, traceback, urllib.request, urllib.error
JOB = "/content/job"; OUT = f"{JOB}/out"; SRC = f"{JOB}/src"; BIN = f"{SRC}/target/release/fllm-rs"; PORT = 18131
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
    try: lines = open(f"{OUT}/{name}.log", errors="replace").read().splitlines()
    except OSError: return
    if pat: lines = [l for l in lines if any(p in l for p in pat)]
    for l in lines[-n:]: log("  |", l[:400])
def smi():
    return subprocess.run("nvidia-smi --query-gpu=name,compute_cap,memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
BAD = []
def verdict(section, ok, detail=""):
    log("VERDICT", section, "PASS" if ok else "FAIL", detail)
    if not ok: BAD.append(f"{section}: {detail}")
    return ok
def server(model, name, args, env=None):
    f = open(f"{OUT}/server-{name}.log", "w")
    p = subprocess.Popen([BIN, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "4096", "--max-seqs", "4"] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, **(env or {})})
    for _ in range(600):
        if p.poll() is not None: raise RuntimeError(f"server {name} ended: " + open(f"{OUT}/server-{name}.log").read()[-1500:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).read(); return p
        except OSError: time.sleep(2)
    p.kill(); raise RuntimeError(f"server {name} not ready")
def stop(p):
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def post(body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code} {e.read().decode()[:300]}"}, time.time() - t
    except Exception as e:
        return {"error": repr(e)}, time.time() - t
    try:
        return json.loads(raw), time.time() - t
    except Exception:
        return {"error": f"unparseable reply: {raw[:300]!r}"}, time.time() - t
def chat(q, extra=None, timeout=1800):
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": 64, "temperature": 0, "top_p": 1, "top_k": 0, "cache_prompt": False}
    if extra: body.update(extra)
    return post(body, timeout)
def tokenize(text):
    """Token ids of a text through the running server, without special tokens."""
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/tokenize", json.dumps({"content": text, "add_special": False}).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())["tokens"]
def row_result(i, reply, seconds, want=None):
    # A failed parse is an ERROR row that never counts as passed.
    if "error" in reply or "choices" not in reply:
        return {"i": i, "status": "ERROR", "error": str(reply)[:300], "seconds": round(seconds, 2)}
    txt = reply["choices"][0]["message"]["content"] or ""
    tm = reply.get("timings") or {}
    row = {"i": i, "status": "ok", "text": txt, "tokens": (reply.get("usage") or {}).get("completion_tokens"),
           "passes": tm.get("diffusion_passes"), "tokens_per_pass": tm.get("diffusion_tokens_per_pass"),
           "tok_s": round(((reply.get("usage") or {}).get("completion_tokens") or 0) / seconds, 2) if seconds else 0,
           "seconds": round(seconds, 2)}
    if want is not None: row["text_eq"] = (txt == want)
    return row

def compare_tokens(got, want, top2=None):
    """The first different token. `top2[k]` holds the two best `[token, probability]` of the reference
    at position k: a near tie is a difference between exactly these two, less than 0.02 apart (the T4 has no BF16, so FP16 rounding can decide it)."""
    if got is None or want is None:
        return {"status": "NOT COMPARED"}
    k = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
    if k is None:
        if len(got) == len(want): return {"status": "EQUAL"}
        return {"status": "DIFFERS", "first_diff": min(len(got), len(want)), "lengths": [len(got), len(want)]}
    row = {"status": "DIFFERS", "first_diff": k, "got": got[k], "want": want[k]}
    if top2 and k < len(top2):
        (a, pa), (b, pb) = top2[k]
        row["reference_top2"] = top2[k]
        if {want[k], got[k]} == {a, b} and pa - pb < 0.02: row["status"] = "NEAR TIE"
    return row

def first_trace_difference(got, want):
    """The first pass whose tokens differ, with the probability each run gives its own choice. Two
    choices of one distribution can only be a near tie when both are close and sum to at most 1."""
    for k, (g, w) in enumerate(zip(got, want)):
        g_tok, g_conf = g[1], g[2]
        if g_tok == w[0]: continue
        rows = [{"position": i, "got": a, "want": b, "got_prob": round(pa, 4), "want_prob": round(pb, 4),
                 "near_tie": abs(pa - pb) < 0.02 and pa + pb <= 1.02}
                for i, (a, b, pa, pb) in enumerate(zip(g_tok, w[0], g_conf, w[1])) if a != b]
        return {"pass": k, "near_tie": bool(rows) and all(r["near_tie"] for r in rows), "rows": rows}
    return None if len(got) == len(want) else {"pass": min(len(got), len(want)), "near_tie": False, "rows": []}

# Calculated floor per pass (weights read once per pass; compute rows x flops).
# SDAR-1.7B bf16 ~4.1 GB, Qwen3-1.7B bf16 ~3.4 GB, Nemotron-3B bf16 ~6.2 GB.
# T4: 320 GB/s, ~20 TFLOP/s FP16 sustained (70 W). L4: ~300 GB/s, ~45 TFLOP/s (derated).
FLOOR = {"t4": (320e9, 20e12), "l4": (300e9, 45e12)}
def floor_ms(bytes_read, flops_per_row, rows, bw, tf):
    return max(bytes_read / bw, flops_per_row * rows / tf) * 1000.0
def dl(repo, files, dest):
    os.makedirs(dest, exist_ok=True)
    cmd = "set -e; cd %s; for f in %s; do curl -sSfL --retry 5 -o $f https://huggingface.co/%s/resolve/main/$f; done" % (dest, " ".join(files), repo)
    return sh(cmd, "dl-" + os.path.basename(dest), 3600)
RESULT = {}
def sdar_card():
    ref = json.load(open(f"{SRC}/scripts/colab/diffusion_lm_reference.json"))
    model = os.path.join(JOB, "sdar17")
    files = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template.jinja", "model.safetensors"]
    if dl("JetLM/SDAR-1.7B-Chat", files, model):
        return verdict("sdar download", False, "curl failed")
    p = server(model, "sdar", ["--device", "cuda"], {"FLLM_DIFF_TRACE_OUT": "1"})
    try:
        rows = []
        for i, r in enumerate(ref):
            reply, dt = chat(r["q"])
            row = row_result(i, reply, dt, r["text"])
            if row["status"] == "ok":
                trace = (reply.get("timings") or {}).get("diffusion_trace") or []
                row["trace_eq"] = ([t[1] for t in trace] == [t[0] for t in r["trace"]])
                diffs = [abs(a - b) for t, w in zip(trace, r["trace"]) if t[1] == w[0] for a, b in zip(t[2], w[1])]
                row["max_conf_diff"] = round(max(diffs), 5) if diffs else None
                row["first_trace_diff"] = first_trace_difference(trace, r["trace"]) if trace else "NOT COMPARED (no trace)"
                row["ref_passes"] = r["passes"]
            rows.append(row)
            log("sdar", i, row["status"], row.get("text_eq"), row.get("trace_eq"), row.get("max_conf_diff"), row.get("first_trace_diff"), f"{dt:.1f}s")
        json.dump(rows, open(f"{OUT}/sdar12.json", "w"), indent=1)
        ok_text = sum(1 for r in rows if r.get("text_eq"))
        ok_trace = sum(1 for r in rows if r.get("trace_eq"))
        errs = sum(1 for r in rows if r["status"] == "ERROR")
        RESULT["sdar"] = {"text_eq": f"{ok_text}/12", "trace_eq": f"{ok_trace}/12", "errors": errs, "rows": rows}
        log("sdar: texts", ok_text, "/12 traces", ok_trace, "/12 errors", errs)
        return verdict("sdar texts+traces", ok_text >= 11 and errs == 0, f"text {ok_text}/12 trace {ok_trace}/12 errors {errs}")
    finally:
        stop(p); time.sleep(3)
SPEED_Q = ["Write a long story about a lighthouse keeper.", "Explain how a steam engine works, step by step.", "Count from 1 to 80 in words."]
def rate(extra=None):
    """Tokens per second between the first and the last piece of a streamed answer of 256 tokens."""
    rows = []
    for q in SPEED_Q[:1] + SPEED_Q:
        body = {"messages": [{"role": "user", "content": q}], "max_tokens": 256, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False, **(extra or {})}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time(); at = []; usage = {}; tm = {}
        for l in urllib.request.urlopen(req, timeout=600):
            if not l.startswith(b"data: {"): continue
            d = json.loads(l[6:]); usage = d.get("usage") or usage; tm = d.get("timings") or tm
            if d.get("choices") and any(v for k, v in d["choices"][0].get("delta", {}).items() if k != "role"): at.append(time.time())
        n = usage.get("completion_tokens", 0)
        rows.append({"q": q, "tokens": n, "first_s": round(at[0] - t0, 3), "all_s": round(at[-1] - t0, 3), "tok_s_all": round(n / (at[-1] - t0), 1), "passes": tm.get("diffusion_passes"), "tokens_per_pass": tm.get("diffusion_tokens_per_pass")})
    return rows[1:]  # the first one warms up
def speed(name, model, args, extra=None):
    p = server(model, name, ["--device", "cuda"] + args, {"FLLM_OUTPUT_CACHE": "off", "FLLM_SPECULATIVE_DEFAULT": "off", "FLLM_DIFF_PROFILE": "1"})
    try:
        RESULT[name] = rate(extra)
        for row in RESULT[name]: log(name, row, "ms/pass", round(1000 * row["all_s"] / row["passes"], 1) if row["passes"] else None)
        times = re.findall(r"diffusion profile (.*?): (\d+) pass.*?forward ([\d.]+) ms/pass, sampler ([\d.]+)", open(f"{OUT}/server-{name}.log", errors="replace").read())
        for kind in sorted({t[0] for t in times}):
            fwd, smp = (sorted(float(t[i]) for t in times if t[0] == kind) for i in (2, 3))
            log(name, kind, "median ms per pass: forward", fwd[len(fwd) // 2], "sampler", smp[len(smp) // 2], "rounds", len(fwd))
    except Exception as e: verdict(name, False, repr(e)[:300])
    finally: stop(p); time.sleep(3)
def speed_all(bw, tf):
    speed("sdar-speed", os.path.join(JOB, "sdar17"), [])
    log("floor sdar bf16 pass of 8 rows ms", floor_ms(4.1e9, 3.4e9, 8, bw, tf))
    dest = os.path.join(JOB, "qwen17")
    if dl("Qwen/Qwen3-1.7B", ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], dest):
        verdict("qwen download", False, "curl failed")
    else: speed("qwen-speed", dest, [])
    for mode in ("autoregressive", "diffusion", "self_speculation"):
        speed(f"nemotron-speed-{mode}", os.path.join(JOB, "nemotron3b"), [], {"diffusion_mode": mode})
    # The official Python speed on the same card, when the reference run produced timings.
    ref_path = os.path.join(OUT, "nem_ref.json")
    if os.path.exists(ref_path):
        try:
            ref = json.load(open(ref_path))
            for mode in ("autoregressive", "diffusion", "self_speculation"):
                rows = ref.get(mode) or []
                secs = [r.get("seconds") for r in rows if isinstance(r, dict) and r.get("seconds")]
                toks = [len(r.get("tokens") or []) for r in rows if isinstance(r, dict)]
                if secs and toks:
                    log("official nemotron", mode, "tok/s", round(sum(toks) / sum(secs), 1), "for", sum(toks), "tokens in", round(sum(secs), 2), "s over", len(secs), "questions")
                RESULT.setdefault("official-speed", {})[mode] = ref.get(mode)
        except Exception as e:
            log("official speed read ERROR", repr(e))

NEM_Q = ["What is 2+2? Answer with just the number.", "What is 17 multiplied by 6? Answer briefly.",
         "What is 144 divided by 12?", "What is the capital of France?", "Name three planets of the solar system."]


def nemotron_card():
    # Official reference in a subprocess (same card, BF16 weights, FP32 softmax in the sampler
    # paths that take it); a mode the installed transformers cannot run is an ERROR row.
    code_path = os.path.join(OUT, "nem_ref.py")
    with open(code_path, "w") as f:
        f.write(NEM_REF)
    rc = sh(f"{sys.executable} {code_path}", "nem-ref", 3600)
    ref_path = os.path.join(OUT, "nem_ref.json")
    ref = {}
    if rc == 0 and os.path.exists(ref_path):
        try: ref = json.load(open(ref_path))
        except Exception as e: log("nem ref parse ERROR", repr(e))
    else:
        log("nem ref rc", rc); tail("nem-ref", n=20)
    model = os.path.join(JOB, "nemotron3b")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download("nvidia/Nemotron-Labs-Diffusion-3B", local_dir=model,
                          ignore_patterns=["*.bin", "*.pth", "rust/**", "mlx/**"])
    except Exception as e:
        return verdict("nemotron download", False, repr(e)[:200])
    results = {}
    plain_text = []  # our autoregressive answers: greedy self-speculation has to repeat them
    for mode in ["autoregressive", "diffusion", "self_speculation"]:
        p = server(model, f"nem-{mode}", ["--device", "cuda"])
        try:
            rows = []
            for i, q in enumerate(NEM_Q):
                reply, dt = chat(q, {"diffusion_mode": mode})
                row = row_result(i, reply, dt)
                want = ref[mode][i] if i < len(ref.get(mode) or []) else {}
                if row["status"] == "ok":
                    ids = tokenize(row["text"])
                    if want:
                        row["text_eq_official"] = row["text"] == want["text"]
                        row["official_passes"] = want["passes"]
                        # special tokens are not part of the text; the probabilities belong to the
                        # generated tokens, so they count only when both tokenizations agree
                        plain = tokenize(want["text"])
                        same = plain == want["tokens"][:len(plain)]
                        row["tokens_official"] = compare_tokens(ids, plain, want.get("top2") if same else None)
                    if mode == "autoregressive": plain_text.append(ids)
                    elif mode == "self_speculation": row["tokens_autoregressive"] = compare_tokens(ids, plain_text[i] if i < len(plain_text) else None)
                rows.append(row)
                log("nem", mode, i, row["status"], "official", row.get("tokens_official"), "own autoregressive", row.get("tokens_autoregressive"), "passes", row.get("passes"), "official", row.get("official_passes"), f"{dt:.1f}s")
            ref_rows = ref.get(mode)
            errs = sum(1 for r in rows if r["status"] == "ERROR")
            if ref_rows:
                states = [r.get("tokens_official", {}).get("status") for r in rows]
                compared = f"{states.count('EQUAL')}/{len(NEM_Q)} equal, {states.count('NEAR TIE')} near ties"
            else:
                compared = "NOT COMPARED"
            results[mode] = {"rows": rows, "text_eq_official": compared, "errors": errs,
                             "official_error": (ref.get("errors") or {}).get(mode)}
            json.dump(results, open(f"{OUT}/nemotron.json", "w"), indent=1)
            log("nem", mode, "eq", compared, "errors", errs, "official_error", results[mode]["official_error"])
        finally:
            stop(p); time.sleep(3)
    RESULT["nemotron"] = results
    ok = all(not v["errors"] and all(r.get("tokens_official", {}).get("status") in ("EQUAL", "NEAR TIE") for r in v["rows"]) for v in results.values())
    described = {m: results[m]["text_eq_official"] for m in results}
    return verdict("nemotron three modes vs official", ok, json.dumps(described))


NEM_REF = '''import json, os, time, torch
from transformers import AutoModel, AutoTokenizer, DynamicCache
OUT = "/content/job/out/nem_ref.json"
Q = ["What is 2+2? Answer with just the number.", "What is 17 multiplied by 6? Answer briefly.",
     "What is 144 divided by 12?", "What is the capital of France?", "Name three planets of the solar system."]
out = {"errors": {}}
try:
    tok = AutoTokenizer.from_pretrained("nvidia/Nemotron-Labs-Diffusion-3B", trust_remote_code=True)
    # The config maps AutoModel only (modeling_nemotron_labs_diffusion.NemotronLabsDiffusionModel);
    # AutoModelForCausalLM refuses this config class. Load as in the model card, then move to bf16.
    m = AutoModel.from_pretrained("nvidia/Nemotron-Labs-Diffusion-3B", trust_remote_code=True).cuda().to(torch.bfloat16)
    m.eval()
    eos = tok.eos_token_id
    # The model file crops its cache to a length; newer transformers only accept the number of tokens to
    # remove, as a negative value. The kept part is the same.
    crop = DynamicCache.crop
    def crop_to(cache, length):
        cut = length - cache.get_seq_length() if length >= 0 else length
        if cut < 0: crop(cache, cut)
    DynamicCache.crop = crop_to
    @torch.no_grad()
    def top2(m, seq, start):
        # the two best tokens of the causal model at every generated position
        for layer in m.encoder.layers:
            if hasattr(layer.self_attn, "diffusion_lm"): layer.self_attn.diffusion_lm = False
        p = torch.softmax(m.diffusion_head(m.encoder(input_ids=seq).last_hidden_state)[0, start - 1:-1].float(), -1)
        v, i = p.topk(2, -1)
        return [[[int(a), round(float(x), 5)] for a, x in zip(ii, vv)] for ii, vv in zip(i, v)]
    for mode in ["autoregressive", "diffusion", "self_speculation"]:
        rows = []
        try:
            for q in Q:
                ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                              return_tensors="pt")["input_ids"].cuda()
                t = time.time()
                if mode == "diffusion":
                    ids2, nfe = m.generate(ids.clone(), max_new_tokens=64, block_length=32, threshold=0.9, temperature=0.0, eos_token_id=eos)
                elif mode == "self_speculation":
                    ids2, nfe = m.linear_spec_generate(ids.clone(), max_new_tokens=64, block_length=32, temperature=0.0, eos_token_id=eos)
                else:
                    ids2, nfe = m.ar_generate(ids.clone(), max_new_tokens=64, temperature=0.0, eos_token_id=eos)
                torch.cuda.synchronize(); seconds = round(time.time() - t, 2)
                gen = ids2[0, ids.shape[1]:].tolist()
                row = {"text": tok.decode(gen, skip_special_tokens=True), "tokens": gen, "passes": int(nfe), "seconds": seconds}
                if mode != "diffusion":
                    row["top2"] = top2(m, ids2, ids.shape[1])
                rows.append(row)
                print(mode, rows[-1]["text"][:60], flush=True)
            out[mode] = rows
        except Exception as e:
            out["errors"][mode] = repr(e); print("mode failed", mode, e, flush=True)
except Exception as e:
    out["errors"]["load"] = repr(e)
    print("official reference unavailable:", e, flush=True)
os.makedirs("/content/job/out", exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
'''


def main():
    log(smi(), "| cores", os.cpu_count())
    name = smi().upper()
    bw, tf = FLOOR["l4"] if "L4" in name else FLOOR["t4"]
    log("floor class:", "L4" if "L4" in name else "T4", f"bw {bw/1e9:.0f} GB/s tf {tf/1e12:.0f} TFLOP/s")
    for _ in range(120):
        if os.path.exists(f"{JOB}/src.ok"): break
        time.sleep(5)
    want = open(f"{JOB}/src.ok").read().split()[0]
    got = subprocess.run(["sha256sum", f"{JOB}/src.tgz"], capture_output=True, text=True).stdout.split()[0]
    assert want == got, "source archive damaged"
    tarfile.open(f"{JOB}/src.tgz").extractall(JOB)
    rc = sh(f"""set -e
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; . $HOME/.cargo/env; cd {SRC}
[ -d third_party/cutlass/include ] || git clone -q --depth 1 -b v4.8.0 https://github.com/NVIDIA/cutlass third_party/cutlass || true
[ -d third_party/flashinfer/include ] || git clone -q --depth 1 -b v0.6.5 https://github.com/flashinfer-ai/flashinfer third_party/flashinfer || true
FLLM_CUDA_ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .) cargo build --release --locked -p fllm-engine --features rust-gpu,cuda --bin fllm-rs""", "build")
    if rc:
        tail("build", n=30); raise RuntimeError("build failed")
    rc = sh(f"{BIN} selftest-gpu --device cuda --only attention,sampling", "selftest", 1800)
    tail("selftest", ["checks", "FAIL", "argmax_prob"])
    verdict("selftest-gpu attention and sampling", rc == 0, f"rc={rc}")
    sdar_card()
    nemotron_card()
    speed_all(bw, tf)
    log("floor qwen bf16 1-row pass ms", floor_ms(3.4e9, 3.4e9, 1, bw, tf))
    log("floor nemotron bf16 32-row pass ms", floor_ms(6.2e9, 2 * (26 * (3072*6144 + 3*3072*9216) + 3072*131072), 32, bw, tf))


try:
    main()
except Exception:
    log("ERROR", traceback.format_exc()[-1500:])
finally:
    log("RESULT", json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in RESULT.items()}))
    log("BAD", BAD)
    shutil.copy(f"{JOB}/job.log", f"{OUT}/job.log")
    with tarfile.open(f"{JOB}/out.tgz", "w:gz") as t:
        t.add(OUT, arcname="out")
    log("ALLDONE")
