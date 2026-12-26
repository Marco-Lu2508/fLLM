#!/usr/bin/env python3
"""Compare fLLM (POST /v1/extract and POST /v1/systemone) with the gliner2
Python package on the same checkpoint.

Strict: the complete result must match (keys, order of lists, labels, span
texts and character offsets) and every probability/confidence must agree
within 0.002. A difference in the number of values is a failure, never a
printed 0.0. Differences are summarised compactly (counts, first differing
path), never dumped in full.

Long texts: the package's plain extract() runs one sequence beyond the
512-token encoder context and silently loses every span past the first
text_len words. The chunked reference is extract_long(), which is what
fLLM's /v1/extract mirrors; cases flagged long=True compare against it.

Usage:
  python3 scripts/gliner2_parity.py --model fastino/gliner2-base-v1 \
      [--url http://127.0.0.1:8000] [--threads 4] [--limit N]

The Python side needs torch + the gliner2 package (pip install "gliner2[local]").
The fLLM side needs a running extraction server for the same checkpoint
(fllm-rs --model <checkpoint> --threads <threads>).
"""
import argparse, json, sys, time, urllib.request

TOL = 0.002

# (name, text, schema, opts) where opts may hold threshold, overlap_policy,
# long (compare against extract_long), systemone (payload key)
CASES = [
    ("alice", "Alice Smith works for Acme Corp. The Widget Pro costs 19.99 dollars and Alice is happy with it.",
     {"entities": {"person": "a person's full name", "organization": "a company or organization name"},
      "structures": {"product": {"fields": [{"name": "name", "dtype": "str"}, {"name": "price"}]}},
      "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}],
      "relations": ["works_for"]}, {}),
    ("empty-text", "", {"entities": ["person"]}, {}),
    ("spaces", "   ", {"entities": ["person", "location"]}, {}),
    ("no-entity", "The quick brown fox jumps over the lazy dog.",
     {"entities": ["person", "product"]}, {}),
    ("unicode", "İstanbul’da café naïve — Zoë Müller met José García in São Paulo.",
     {"entities": ["person", "location"]}, {}),
    ("german", "Angela Merkel traf sich mit Olaf Scholz in Berlin und München.",
     {"entities": ["person", "location"]}, {}),
    ("french", "Marie Curie a découvert le radium à Paris en 1898.",
     {"entities": ["person", "location", "product"]}, {}),
    ("spanish", "Carlos Ruiz trabaja para Telefónica en Madrid desde 2020.",
     {"entities": ["person", "organization", "location"]}, {}),
    ("numbers", "Order 4821 for 3 laptops at $1,299.50 each, total $3,898.50, arrives 2026-01-15.",
     {"structures": {"order": {"fields": [{"name": "item"}, {"name": "price", "dtype": "str"}, {"name": "date", "dtype": "str"}]}},
      "entities": ["product"]}, {}),
    ("nested-candidates", "The New York City subway system is busy today.",
     {"entities": ["location", "organization"]}, {}),
    ("long-ids", "See IMG Bosch-eBike-LEDRemote-ABS-BES3-MY2023.png for wiring details and part ABS-2.",
     {"entities": ["product", "code"]}, {}),
    ("email-url", "Contact bob@example.com or visit https://example.com/docs?q=1 for details.",
     {"entities": ["email", "url"]}, {}),
    ("choice-field", "A large item in stock.",
     {"structures": {"item": {"fields": [{"name": "size", "dtype": "str", "choices": ["small", "large"]}, {"name": "name", "dtype": "str"}]}}}, {}),
    ("choice-list", "The large red outdoor item arrived.",
     {"structures": {"item": {"fields": [{"name": "color", "choices": ["red", "blue", "green"]}]}}}, {}),
    ("multilabel", "Great camera quality, decent performance, but poor battery life.",
     {"classifications": [{"task": "aspects", "labels": ["camera", "performance", "battery", "display", "price"],
                            "multi_label": True, "cls_threshold": 0.4}]}, {}),
    ("classification-desc", "I love this, it is wonderful.",
     {"classifications": [{"task": "sentiment", "labels": {"positive": "happy and pleased", "negative": "sad and displeased"}}]}, {}),
    ("classification-prompt", "The treaty was signed in Paris in 1992.",
     {"classifications": [{"task": "answer", "labels": ["yes", "no"], "prompt": "Did the treaty enter into force in 1992?"}]}, {}),
    ("topk-multilabel", "Great camera, decent performance, but poor battery and display.",
     {"classifications": [{"task": "aspects", "labels": ["camera", "performance", "battery", "display", "price"],
                            "multi_label": True, "cls_threshold": 0.1, "top_k": 2}]}, {}),
    ("relation-desc", "Alice Smith works for Acme Corp.",
     {"relations": {"works_for": "employment relation"}}, {}),
    ("two-relations", "Alice founded Acme in 2010. Bob joined Acme in 2012.",
     {"relations": ["founded", "works_for"], "entities": ["person", "organization"]}, {}),
    ("multi-instance", "The iPhone 15 Pro costs $999 and the Pixel 8 costs $699.",
     {"structures": {"product": {"fields": [{"name": "name", "dtype": "str"}, {"name": "price", "dtype": "str"}]}}}, {}),
    ("two-structures", "Order 4821: 3 laptops at $1,299.50. Order 4822: 1 phone at $899.",
     {"structures": {"order": {"fields": [{"name": "number", "dtype": "str"}, {"name": "item"}, {"name": "price", "dtype": "str"}]},
                     "shipment": {"fields": [{"name": "carrier", "dtype": "str"}]}}}, {}),
    ("dtype-str-none", "Nothing to see here.",
     {"entities": {"person": {"dtype": "str"}}}, {}),
    ("threshold-high", "Alice Smith works for Acme Corp.",
     {"entities": ["person"]}, {"threshold": 0.99}),
    ("threshold-low", "The quick brown fox jumps over the lazy dog.",
     {"entities": ["person", "animal"]}, {"threshold": 0.05}),
    ("per-field-thresholds", "Alice Smith works for Acme Corp in Paris.",
     {"entities": {"person": {"threshold": 0.9}, "organization": {"threshold": 0.1}, "location": {}}}, {}),
    ("punct-only", "...?!", {"entities": ["person"]}, {}),
    ("newlines", "Alice Smith\nworks for Acme Corp.\nShe lives in Paris.",
     {"entities": ["person", "organization", "location"]}, {}),
    ("quotes", "\"Alice Smith\" said 'hello' to Bob Jones.",
     {"entities": ["person"]}, {}),
    ("combining", "Cafe\u0301 Zo\u00eb and Jose\u0301 met in Zu\u0308rich today.",
     {"entities": ["person", "location"]}, {}),
    ("emoji", "Alice Smith 🎉 visited Paris 🗼 with Bob Jones.",
     {"entities": ["person", "location"]}, {}),
    ("long-text", ("Bob Jones met Alice Smith in Paris. Carol White joined them at the café. " * 40)
     + "Dave Brown arrived late with the report.",
     {"entities": ["person", "location"]}, {"long": True}),
    ("long-multi", ("The iPhone 15 Pro costs $999. " * 45) + ("The Pixel 8 costs $699. " * 45),
     {"structures": {"product": {"fields": [{"name": "name", "dtype": "str"}, {"name": "price", "dtype": "str"}]}},
      "classifications": [{"task": "sentiment", "labels": ["positive", "negative"]}]}, {"long": True}),
    ("overlap-allow", "The New York City subway system is busy today.",
     {"entities": ["location", "organization"]}, {"overlap_policy": "allow"}),
    ("overlap-nested", "The New York City subway system is busy today.",
     {"entities": ["location", "organization"]}, {"overlap_policy": "nested"}),
    ("overlap-longest", "The New York City subway system is busy today.",
     {"entities": ["location", "organization"]}, {"overlap_policy": "longest"}),
    ("overlap-flat", "The New York City subway system is busy today.",
     {"entities": ["location", "organization"]}, {"overlap_policy": "flat"}),
    ("attributes", "Alice Smith is wonderful and happy. Bob Jones is terrible.",
     {"entities": ["person"], "entity_attributes": {"sentiment": {"labels": ["positive", "negative"]}}}, {}),
    ("attributes-choice", "The large red item is wonderful. The small blue item is terrible.",
     {"entities": ["person"],
      "structures": {"item": {"fields": [{"name": "size", "dtype": "str", "choices": ["small", "large"]},
                                         {"name": "color", "choices": ["red", "blue"]},
                                         {"name": "name", "dtype": "str"}]}},
      "entity_attributes": {"sentiment": {"labels": ["positive", "negative"], "multi_label": True, "threshold": 0.3}}}, {}),
    ("attributes-applies", "Alice Smith won in Paris. Acme Corp hired Bob Jones.",
     {"entities": ["person", "organization"],
      "entity_attributes": {"sentiment": {"labels": ["positive", "negative"], "applies_to": ["organization"]}}}, {}),
    ("attributes-qualified", "Alice Smith is wonderful.",
     {"entities": ["person"],
      "entity_attributes": {"sentiment": {"labels": ["positive", "negative"], "qualify_labels": True}}}, {}),
    ("choice-and-attrs", "A large wonderful item and a small terrible item arrived.",
     {"structures": {"item": {"fields": [{"name": "size", "choices": ["small", "large"]},
                                         {"name": "mood", "dtype": "str", "choices": ["wonderful", "terrible"]}]}},
      "entities": ["product"],
      "entity_attributes": {"sentiment": {"labels": ["positive", "negative"]}}}, {}),
    ("cjk", "田中太郎は東京に住んでいます。佐藤花子もそこにいます。",
     {"entities": ["person", "location"]}, {}),
    ("cjk-long", "田中太郎は東京に住んでいます。佐藤花子もそこにいます。" * 15,
     {"entities": ["person", "location"]}, {"long": True}),
    ("arabic", "زار محمد القاهرة والتقى بأحمد في الرياض.",
     {"entities": ["person", "location"]}, {}),
    ("mixed-lang", "Alice Smith travaille chez Acme à Paris, und Bob Jones wohnt in Berlin.",
     {"entities": ["person", "organization", "location"]}, {}),
    ("systemone-basic", "",
     {"state": "I was charged twice for my order and nobody has replied.",
      "questions": {
          "route": {"type": "choice", "instructions": "Which team should handle this?",
                    "criteria": {"billing": "payment problems", "shipping": "delivery problems"}},
          "angry": {"type": "noul", "instructions": "Is the customer angry?"},
          "urgency": {"type": "score", "instructions": "How urgent is this?",
                      "criteria": ["can wait", "this week", "today"]}}}, {"systemone": True}),
    ("systemone-single", "",
     {"state": "The meeting moved to Tuesday at noon in the Berlin office.",
      "questions": {"where": {"type": "choice", "instructions": "Where is the meeting?",
                              "criteria": {"Berlin office": None, "remote": None}}}}, {"systemone": True}),
]

def post(url, path, payload):
    req = urllib.request.Request(url + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

def diff_summary(a, b, path="", tol=TOL):
    """Return (problem, max_prob_diff). Strict: any structural difference,
    length difference or probability outside tol is a problem."""
    worst = [0.0]
    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            if list(x.keys()) != list(y.keys()):
                return f"{p or '.'}: keys differ py={list(x.keys())} rs={list(y.keys())}"
            for k in x:
                r = walk(x[k], y[k], f"{p}.{k}" if p else str(k))
                if r:
                    return r
            return None
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return f"{p or '.'}: length differs py={len(x)} rs={len(y)}"
            for i, (u, v) in enumerate(zip(x, y)):
                r = walk(u, v, f"{p}[{i}]")
                if r:
                    return r
            return None
        if isinstance(x, float) or isinstance(y, float):
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
                return f"{p}: type differs py={x!r} rs={y!r}"
            d = abs(float(x) - float(y))
            worst[0] = max(worst[0], d)
            if d > tol:
                return f"{p}: probability differs py={x} rs={y} (diff {d:.2e} > {tol})"
            return None
        if x != y:
            return f"{p or '.'}: value differs py={x!r} rs={y!r}"
        return None
    problem = walk(a, b, path)
    return problem, worst[0]

def compare_extract(name, text, schema, opts, url, model):
    from gliner2.inference.schema import Schema
    sch = Schema.from_dict(schema)
    kwargs = dict(threshold=opts.get("threshold", 0.5), include_confidence=True, include_spans=True)
    if opts.get("overlap_policy"):
        kwargs["overlap_policy"] = opts["overlap_policy"]
    t0 = time.time()
    if opts.get("long"):
        py = model.extract_long(text, sch, **kwargs)
    else:
        py = model.extract(text, sch, **kwargs)
    py_s = time.time() - t0
    payload = {"text": text, "schema": schema, "threshold": kwargs["threshold"]}
    if opts.get("overlap_policy"):
        payload["overlap_policy"] = opts["overlap_policy"]
    t0 = time.time()
    rs = post(url, "/v1/extract", payload)["data"][0]
    rs_s = time.time() - t0
    problem, worst = diff_summary(py, rs)
    status = "OK" if problem is None else "DIFF"
    print(f"{name:22s} {status} max_dprob={worst:.2e} py={py_s:.2f}s rs={rs_s:.2f}s")
    if problem:
        print(f"  {problem}")
    return problem is None, worst, py_s, rs_s

def compare_systemone(name, payload_in, url, model):
    """Strict: hook `model.classifier`, softmax its logits, and compare
    EVERY option probability of /v1/systemone (and the derived choice,
    score and noul) against the package's own softmax. No winner-only or
    self-consistency checks."""
    state = payload_in["state"]
    questions = payload_in["questions"]
    # One classifier call per question, in order.
    captured = []
    handle = model.classifier.register_forward_hook(lambda mod, i, o: captured.append(o.detach().float().reshape(-1)))
    try:
        from gliner2.inference.schema import Schema
        classifications = []
        for q in questions.values():
            item = {"task": q["instructions"]}
            crit = q.get("criteria")
            if q["type"] == "choice":
                if any(v for v in crit.values()):
                    item["labels"] = {k: ("" if v is None else v) for k, v in crit.items()}
                else:
                    item["labels"] = list(crit.keys())
            elif q["type"] == "score":
                item["labels"] = {str(i): d for i, d in enumerate(crit)}
            elif q["type"] == "noul":
                item["labels"] = ["false", "true"]
            classifications.append(item)
        captured.clear()
        model.extract(state, Schema.from_dict({"classifications": classifications}), include_confidence=True)
    finally:
        handle.remove()
    if len(captured) != len(classifications):
        return False, 0.0, 0.0, 0.0
    import torch
    t0 = time.time()
    rs_full = post(url, "/v1/systemone", {"state": state, "questions": questions})
    rs_s = time.time() - t0
    answers = rs_full["answers"]
    problem = None
    worst = 0.0
    n_probs = 0
    for (qid, q), logits in zip(questions.items(), captured):
        expected = torch.softmax(logits, -1).tolist()
        rs_ans = answers.get(qid)
        if rs_ans is None:
            problem = f"{qid}: missing in rs answers"
            break
        if q["type"] == "noul":
            got = [rs_ans.get("noul")]
            want = [expected[1]]
        else:
            probs = rs_ans.get("probabilities", {})
            if len(probs) != len(expected):
                problem = f"{qid}: {len(probs)} probabilities for {len(expected)} options"
                break
            got = list(probs.values())
            want = expected
            # Option order: choice keys in criteria order, score keys "0".."n-1".
            if q["type"] == "choice":
                want_keys = list(q["criteria"].keys())
                got_keys = list(probs.keys())
                if got_keys != want_keys:
                    problem = f"{qid}: option order differs rs={got_keys} want={want_keys}"
                    break
                got = [probs[k] for k in want_keys]
        if len(got) != len(want):
            problem = f"{qid}: probability count differs rs={len(got)} want={len(want)}"
            break
        for g, w in zip(got, want):
            n_probs += 1
            d = abs(g - w)
            worst = max(worst, d)
            if d > TOL:
                problem = f"{qid}: probability differs rs={g} want={w} (diff {d:.2e} > {TOL})"
                break
        if problem:
            break
        # Derived fields must follow from the same probabilities.
        if q["type"] == "choice":
            best = max(range(len(want)), key=lambda i: want[i])
            want_choice = list(q["criteria"].keys())[best]
            if rs_ans.get("choice") != want_choice:
                problem = f"{qid}.choice: rs={rs_ans.get('choice')!r} want={want_choice!r}"
                break
        elif q["type"] == "score":
            want_score = sum(i * p for i, p in enumerate(want))
            if abs(rs_ans.get("score", -1) - want_score) > TOL:
                problem = f"{qid}.score: rs={rs_ans.get('score')} want={want_score}"
                break
    status = "OK" if problem is None else "DIFF"
    print(f"{name:22s} {status} max_dprob={worst:.2e} probs={n_probs} rs={rs_s:.2f}s")
    if problem:
        print(f"  {problem}")
    return problem is None, worst, 0.0, rs_s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fastino/gliner2-base-v1")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import torch
    try:
        import torch.jit._script as _jit_script
        if not hasattr(torch.jit, "script"):
            torch.jit.script = _jit_script.script
    except Exception:
        pass
    torch.set_num_threads(args.threads)
    from gliner2 import GLiNER2
    model = GLiNER2.from_pretrained(args.model)
    model.eval()
    cases = CASES[:args.limit] if args.limit else CASES
    failures = 0
    worst = 0.0
    py_t = rs_t = 0.0
    for name, text, schema, opts in cases:
        if opts.get("systemone"):
            ok, w, p, r = compare_systemone(name, schema, args.url, model)
        else:
            ok, w, p, r = compare_extract(name, text, schema, opts, args.url, model)
        worst = max(worst, w)
        py_t += p; rs_t += r
        if not ok:
            failures += 1
    print(f"\ncases={len(cases)} failures={failures} worst_prob_diff={worst:.2e} py_total={py_t:.2f}s rs_total={rs_t:.2f}s")
    return 1 if failures else 0

if __name__ == "__main__":
    sys.exit(main())
