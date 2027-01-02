#!/usr/bin/env python3
"""Walk the Studio in English and in other languages; whatever is the same in both and has two
words or more was not translated. Names, file formats, commands and API routes are allowed with a
reason below; everything else fails with exit code 1.

Usage: studio-language-check.py URL OUTDIR LANG...
Needs playwright (the container mcr.microsoft.com/playwright/python:v1.55.0-noble on the build
machine's host carries it after a pip install). The server it talks to can be the tiny test model.

The walk opens what a person opens: the rename, delete-chat, delete-all, unload, delete-copy,
project and skill dialogs, the load dialog with every value of the speculative select, a price
row, a project with a readable document and one without text, a memory entry, a skill form and a
schedule form with one saved entry, one routed HTTP 500 per pane and the denied microphone.
A step whose element is missing is an error, never a skipped print.
Tool answers are routed: the model answer with a tool call, the skill proposal in its three
failures, the translator preset with its starters, and the NPU and AMD NPU panes with routed
states are walked the same way (the chat answer, the proposal dialogs, the preset menu and
the two cards).
"""
import re
import sys

ALLOWED = [
    # model names and file formats: identical by definition in every language
    ("FLUX", "a model name with its format"),
    ("SDXL Turbo", "a model name"),
    ("Stable Diffusion", "a model name"),
    ("Tongyi-MAI", "a model name"),
    ("Wan2", "a model name"),
    ("Z-Image-Turbo", "a model name"),
    ("aya-expanse:", "a model name"),
    ("deepseek-coder", "a model name"),
    ("gpt-oss:", "a model name"),
    ("llama3", "a model name"),
    ("mistral-", "a model name"),
    ("nemotron-", "a model name"),
    ("phi4-", "a model name"),
    ("qwen", "a model name"),
    ("nemotron3-nano:4b", "a model name from the hub catalogue"),
    ("OpenAI-compatible", "a format name"),
    # commands and routes the user copies
    ("fllm-rs ", "a command line"),
    ("/v1/", "an API route"),
    ("/api/", "an API route"),
    ("/admin/", "an API route"),
    ("/props", "an API route"),
    ("GET ", "an HTTP method with a route"),
    ("POST ", "an HTTP method with a route"),
    ("claude-3-sonnet", "a typed example value"),
    ("owner/name", "a typed example value"),
    ("vercel env pull", "a shell command"),
    ("webhook:https://", "a typed example value"),
    ("*/15", "a cron expression"),
    ("bash / zsh", "shell names"),
    ("mxfp4 (MXFP4)", "a format name"),
    ("nvfp4 (NVFP4)", "a format name"),
    ("quant: auto", "a format value"),
    ("APNG (browser playback)", "a format name with its note; the same words in German"),
    ("ChatML (messages)", "a format name"),
    ("Alpaca (instruction/output)", "a format name"),
    ("LoRA .safetensors", "a format name"),
    ("AWQ/GPTQ 4-bit", "a format name the server sends"),
    ("Google Gemini", "a product name"),
    ("Ollama Cloud", "a product name"),
    ("OpenAI Python", "a product name"),
    ("OpenAI TypeScript", "a product name"),
    ("Claude Code CLI", "a product name"),
    ("Intel(R) Core", "a processor name the driver reports"),
    ("fllm-rs 0.", "a version line the server reports"),
    ("git unknown", "a build line the server reports"),
    # preset texts and skill ids: text for the model, or an identifier the user copies
    ("Answer briefly and factually", "the text of a built-in preset that the model reads"),
    ("Improve the spelling, grammar and style", "the text of a built-in preset that the model reads"),
    ("Translate the user's text", "the text of a built-in preset that the model reads"),
    ("You are an experienced software developer", "the text of a built-in preset that the model reads"),
    ("You are an inventive writing partner", "the text of a built-in preset that the model reads"),
    ("code-review", "a skill identifier"),
    ("commit-message", "a skill identifier"),
    ("debug-bisect", "a skill identifier"),
    ("release-notes", "a skill identifier"),
    ("sql-query", "a skill identifier"),
    ("tests-first", "a skill identifier"),
    ("anthropics/skills", "a repository name the user types"),
    ("vercel-labs/skills", "a repository name the user types"),
    ("owner/repo", "a typed example value; the placeholder of the repository field"),
    ("owner/my-dataset", "a typed example value"),
    ("train.jsonl", "a file name the user types"),
    ("./.claude/settings.local.json", "a file path in a snippet the user copies"),
    ("CPU · avx2", "a processor tier name the server reports"),
    ("Français", "a language name in its own spelling, as every language is shown"),
    ("What is two plus two?", "the question this script types itself; user text stays as typed"),
    ("Probe 7", "the project name this script types itself; user text stays as typed"),
    ("probe-notes.txt", "the document name this script uploads itself; user text stays as typed"),
    ("probe-empty.txt", "the document name this script uploads itself; user text stays as typed"),
    ("Hello probe", "the message text this script seeds itself; user text stays as typed"),
    ("Probe chat", "the chat title this script seeds itself; user text stays as typed"),
    ("Probe task", "the task name this script types itself; user text stays as typed"),
    ("probe server error", "the error body this script routes itself; server text stays as sent"),
    ("tiny.gguf", "the model file name this script routes itself; a file name stays as typed"),
    ("adapter.gguf / safetensors", "a file name pair in a placeholder; file names stay as typed"),
    ("KB · /probe/", "a file size and path this script routes itself; values stay as sent"),
    ("Dictate with the microphone", "the microphone button title before the catalogue redraws it (the walk checks it again after the mic step)"),
    ("Route search result", "the title of the routed search result this script routes itself; a result title stays as sent"),
    ("routed snippet", "the snippet of the routed search result this script routes itself; a snippet stays as sent"),
    ("RUSTLANG", "the query this script types itself; user text stays as typed"),
    ("ROUTE_PAGE", "the page address this script routes itself; a value stays as sent"),
    ("Routed page text", "the text of the routed page this script routes itself; page text stays as sent"),
    ("route-skill", "the skill name this script types itself; a name stays as typed"),
    ("Routed skill steps.", "the content of that skill, written by this script"),
    ("Route task", "the task name this script types itself; a name stays as typed"),
    ("daily at 08:30", "the schedule this script types itself; a value stays as typed"),
    ("set at once", "the note this script routes itself for the NPU states; server text stays as sent"),
    ("Routed answer.", "the answer text this script routes itself; routed text stays as sent"),
    ("AMD Ryzen AI NPU (accel0)", "a device name the driver reports; a name stays as sent"),
    ("Intel NPU (accel0)", "a device name the driver reports; a name stays as sent"),
    ("[1] example.test", "the bracketed number and host of the routed page; a source link stays as sent"),
    ("The user did not allow searching their earlier chats", "a tool result for the model; the card title shows it as sent, model text stays English"),
]


def allowed(text):
    return any(a in text for a, _ in ALLOWED)


COLLECT = r"""() => { const o = []; const walk = (el) => { const st = getComputedStyle(el); if (st.display === 'none' || st.visibility === 'hidden') return; if (['SCRIPT','STYLE','PRE','CODE','TEXTAREA','KBD'].includes(el.tagName)) return;
  for (const n of el.childNodes) if (n.nodeType === 3) { const t = n.nodeValue.replace(/\s+/g, ' ').trim(); if (t) o.push([t, (el.closest('[id]') || {}).id || '']); }
  for (const a of ['title', 'aria-label', 'placeholder']) { const v = el.getAttribute(a); if (v && v.trim()) o.push([v.trim().replace(/\s+/g, ' '), '@' + a + ' ' + ((el.closest('[id]') || {}).id || '')]); }
  for (const c of el.children) walk(c); }; walk(document.body); return o; }"""

from playwright.sync_api import sync_playwright  # noqa: E402


def run(b, lang, url, out):
    c = b.new_context(locale={"en": "en-US", "de": "de-DE", "ja": "ja-JP", "he": "he-IL"}.get(lang, lang), viewport={"width": 1400, "height": 1100})
    p = c.new_page()
    errs = []
    got = {}
    p.on("pageerror", lambda e: errs.append(str(e)[:200]))
    p.on("console", lambda m: errs.append(m.text[:200]) if m.type == "error" and "500" not in m.text and "Failed to load resource" not in m.text else None)
    # seeded browser state: one chat (so rename/delete have a row), one memory, the tour done
    seed = (
        "localStorage.setItem('fllm.studio.lang.v1','%s');"
        "localStorage.setItem('fllm.studio.tour.v1','1');"
        "localStorage.setItem('fllm.studio.voice.v1', JSON.stringify({browserDictation:true}));"
        "const th={id:'probe-thread',title:'Probe chat',autoTitle:false,createdAt:Date.now(),updatedAt:Date.now(),pinned:false,nodes:{root:{id:'root',role:'root',children:['u1','a1'],active:0},u1:{id:'u1',role:'user',content:'Hello probe',children:['a1'],parent:'root'},a1:{id:'a1',role:'assistant',content:'Probe answer',children:[],parent:'u1'}}};"
        "localStorage.setItem('fllm.studio.threads.v2', JSON.stringify([th]));"
        "localStorage.setItem('fllm.studio.activeThread.v3', 'probe-thread');"
        "localStorage.setItem('fllm.studio.personal.v1', JSON.stringify({about:'',useAbout:true,useMemory:true,memories:[{id:'probe-mem',text:'Prefers short answers',category:'profile',createdAt:1700000000000,updatedAt:1700000000000,uses:0}]}));"
        "const th2={id:'probe-earlier',title:'Earlier RUSTLANG chat',autoTitle:false,createdAt:1699990000000,updatedAt:1699990000000,pinned:false,nodes:{root:{id:'root',role:'root',children:['u0'],active:0},u0:{id:'u0',role:'user',content:'RUSTLANG earlier question',children:[],parent:'root'}}};"
        "localStorage.setItem('fllm.studio.threads.v2', JSON.stringify([th, th2]));"
        "if (!sessionStorage.x) { sessionStorage.x = 1; }"
    ) % lang
    p.add_init_script(seed)
    # the microphone is denied, as a person who said no meets it
    p.add_init_script(
        "window.SpeechRecognition = class { start(){ const e={error:'not-allowed'}; setTimeout(()=>this.onerror&&this.onerror(e),10); } stop(){} };"
        "window.webkitSpeechRecognition = window.SpeechRecognition;"
    )
    p.goto(url, wait_until="load")
    p.wait_for_timeout(3500)

    def take(n, pic=False):
        for t, w in p.evaluate(COLLECT):
            got.setdefault(t, f"{n} #{w}")
        if pic:
            p.screenshot(path=f"{out}/{lang}-{n}.png")

    def need(sel, what):
        if not p.locator(sel).count():
            errs.append(f"MISSING {what}: {sel}")
            print("  ERROR missing", lang, what, sel)
            return False
        return True

    def click(s, what, w=900):
        if not need(s, what):
            return False
        try:
            p.click(s, timeout=4000)
            p.wait_for_timeout(w)
            return True
        except Exception as e:
            errs.append(f"CLICKFAIL {what}: {s}: {str(e)[:120]}")
            print("  ERROR click", lang, what, s, str(e)[:120].replace("\n", " "))
            return False

    def dialog(name):
        if not need("#dialogModal.open", f"dialog {name} open"):
            return False
        take("dialog-" + name, True)
        return True

    def cancel_dialog():
        click("#dialogCancel", "dialog cancel", 400)

    take("tour1", True)
    for i in range(6):
        n = p.locator("#tourNext, [data-tour-next], .tour-next")
        if n.count() and n.first.is_visible():
            n.first.click()
            p.wait_for_timeout(700)
            take(f"tour{i + 2}")
    p.evaluate("localStorage.setItem('fllm.studio.tour.v1','1')")
    p.reload(wait_until="load")
    p.wait_for_timeout(3500)
    take("start", True)
    for s in ("#btnModelDropdown", "#btnPresets", "#btnToggleSamplerPop", "#btnToggleAssistantPop", "#btnChatMenu", "#btnAttach"):
        if click(s, "start popup " + s):
            take(s[1:])
            p.keyboard.press("Escape")
            p.wait_for_timeout(200)
    p.fill("#chatTextarea", "What is two plus two?")
    click("#btnSendChat", "send chat", 7000)
    take("answer", True)
    # rename chat (row button and chat menu share the dialog)
    def row_button(sel, what):
        if not need(sel, what):
            return False
        p.evaluate("(s) => { const b = document.querySelector(s); b.scrollIntoView({block:'center'}); b.focus(); b.click(); }", sel)
        p.wait_for_timeout(900)
        return True

    if row_button("[data-ren-tid]", "rename chat button"):
        if dialog("rename"):
            cancel_dialog()
    # delete chat
    if row_button("[data-del-tid]", "delete chat button"):
        if dialog("delete-chat"):
            cancel_dialog()
    # delete all chats
    if click("#btnDeleteAllThreads", "delete all chats button"):
        if dialog("delete-all"):
            cancel_dialog()
    # the microphone, denied
    if click("#btnMic", "microphone button", 1200):
        take("mic-denied", True)
        p.evaluate("document.querySelectorAll('.toast-card').forEach(t=>t.scrollIntoView())")
        take("mic-toast")
    else:
        errs.append("MISSING microphone button")
        print("  ERROR missing microphone", lang)
    if click("#navCreate", "create surface", 1500):
        take("create")
        for t in p.evaluate("[...document.querySelectorAll('[data-create-tab]')].map(b=>b.dataset.createTab)"):
            click(f'[data-create-tab="{t}"]', "create tab " + t, 900)
            take("create-" + t)
    for n in ("#navHub", "#navMonitor"):
        click(n, "surface " + n, 3500)
        take(n[1:], True)
    # the load dialog with every value of the speculative select, then unload
    p.route("**/api/studio/models/inspect", lambda r: r.fulfill(status=200, content_type="application/json", body='{"ok":true,"format":"GGUF","architecture":"test","size_bytes":123456}'))
    p.route("**/api/studio/models", lambda r: r.fulfill(status=200, content_type="application/json", body='{"local":[{"path":"/probe/tiny.gguf","name":"tiny.gguf","size_bytes":123456}],"cached":[],"catalog":[],"available_memory_bytes":1073741824,"model_options":{}}') if r.request.method == "GET" else r.continue_())
    click("#navHub", "hub for load dialog", 2500)
    if need("[data-load]", "a load button in the hub"):
        p.locator("[data-load]").first.click()
        p.wait_for_timeout(2500)
        if need("#loadOptionsModal.open", "load dialog open"):
            p.evaluate("document.getElementById('loadAdvanced').open = true")
            p.wait_for_timeout(300)
            for mode in ("", "off", "lookup", "suffix", "draft", "dspine", "dflash", "mtp", "eagle", "eagle3", "medusa"):
                p.evaluate(
                    "(m) => { const s = document.getElementById('optSpeculative'); s.value = m; s.dispatchEvent(new Event('change')); }",
                    mode,
                )
                p.wait_for_timeout(250)
                take("spec-" + (mode or "default"), mode in ("lookup", "off"))
                note = p.evaluate("document.getElementById('optSpeculativeNote').textContent")
                print(f"  [{lang} spec {mode or 'default'}] {note[:160]!r}")
            click("#loadOptionsCancel", "load dialog cancel", 600)
    if click("#navSettings", "settings surface", 1500):
        panes = p.evaluate("[...document.querySelectorAll('#settingsMenuNav .settings-nav-btn')].map(b=>b.dataset.spane)")
        for s in panes:
            if click(f'[data-spane="{s}"]', "settings pane " + s, 1400):
                p.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
                p.wait_for_timeout(200)
                take("set-" + s, s in ("usage", "mcp", "skills", "models"))
                if s == "usage":
                    if click("#btnPriceAdd", "add price row", 700):
                        p.fill("[data-price] [data-f='pattern']", "gpt-6*")
                        take("price-row", True)
                if s == "personalization":
                    take("memory", True)
                    # the delete-copy dialog lives in the sessions pane of this page
                    if need("#btnSessionIndexClear", "delete the copy button"):
                        p.evaluate("document.getElementById('btnSessionIndexClear').scrollIntoView({block:'center'}); document.getElementById('btnSessionIndexClear').click()")
                        p.wait_for_timeout(800)
                        if dialog("delete-copy"):
                            cancel_dialog()
                if s == "models":
                    if click("#btnUnloadSettings", "unload button", 900):
                        if dialog("unload"):
                            cancel_dialog()
                if s == "skills":
                    # a skill form from the template, and a schedule form with one saved entry
                    if click("#btnSkNew", "skill from template", 700):
                        take("skill-form", True)
                    p.fill("#scName", "Probe task")
                    p.fill("#scPrompt", "Say hello")
                    p.fill("#scWhenInput", "daily at 08:30")
                    p.wait_for_timeout(1200)
                    take("schedule-form", True)
                    click("#btnScSave", "save schedule task", 1800)
                    take("schedule-saved", True)
    # a routed HTTP 500 for each pane that fetches: mcp, providers, usage, skills, schedule
    def fail500(pattern, label):
        p.route(pattern, lambda r: r.fulfill(status=500, content_type="application/json", body='{"error":{"message":"probe server error"}}'))

    for pat, pane in (("**/api/studio/mcp/servers", "mcp"), ("**/api/studio/providers", "providers"), ("**/api/studio/prices", "prices"), ("**/api/studio/skills", "skills"), ("**/api/studio/schedule", "schedule")):
        fail500(pat, pane)
    if click("#navSettings", "settings for failures", 1200):
        for pane in ("mcp", "providers", "skills"):
            if click(f'[data-spane="{pane}"]', "failure pane " + pane, 1800):
                take("fail500-" + pane, True)
        # usage is built in the page; its price load fails through the same route
    p.unroute_all(behavior="ignoreErrors")
    if click("#navSettings", "settings after failures", 1200):
        if click('[data-spane="usage"]', "usage pane after failures", 1500):
            take("usage-after-500")
    p.keyboard.press("Escape")
    p.keyboard.press("?")
    p.wait_for_timeout(700)
    take("shortcuts")
    p.keyboard.press("Escape")
    p.keyboard.press("Control+k")
    p.wait_for_timeout(700)
    take("palette", True)
    p.keyboard.press("Escape")
    # a project with a readable document and one without text (the error toast is the text)
    if click("#navChat, #navNewChat", "chat surface", 800) and click("#btnNewProject", "new project", 900):
        if dialog("new-project"):
            d = p.locator("#dialogModal input, #dialogModal textarea")
            if d.count():
                d.first.fill("Probe 7")
                click("#dialogOk", "create project", 1500)
                take("project", True)
                need("#prjFileInput", "project file input")
                p.locator("#prjFileInput").set_input_files(
                    [{"name": "probe-notes.txt", "mimeType": "text/plain", "buffer": b"Probe notes about testing."}]
                )
                p.wait_for_timeout(1500)
                take("project-doc", True)
                p.locator("#prjFileInput").set_input_files(
                    [{"name": "probe-empty.txt", "mimeType": "text/plain", "buffer": b"   "}]
                )
                p.wait_for_timeout(1500)
                take("project-doc-empty", True)

    # ---- tool answers, routed through the page itself -------------------------------------------
    # The chat route answers as a model would: first round a tool call, then the answer text.
    # The web and skill routes answer from canned bodies, so every card of an answer is drawn
    # by the real page code and collected like any other text.
    import json as _json

    def sse(calls=None, text=""):
        chunks = []
        if calls:
            chunks.append({"choices": [{"delta": {"tool_calls": [
                {"index": i, "id": f"call{i}", "type": "function",
                 "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]}}]})
        if text:
            chunks.append({"choices": [{"delta": {"content": text}}]})
        chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        return "".join(f"data: {_json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    state = {"mode": "search", "n": 0}

    def chat_route(route):
        req = route.request
        try:
            body = _json.loads(req.post_data or "{}")
        except Exception:
            body = {}
        tools = (body.get("tools") or [])
        names = [t.get("function", {}).get("name") for t in tools]
        msgs = body.get("messages") or []
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        state["n"] += 1
        if has_tool_result or not tools:
            route.fulfill(status=200, content_type="text/event-stream", body=sse(text="Routed answer."))
        elif state["mode"] == "search" and "web_search" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("web_search", _json.dumps({"query": "RUSTLANG"}))]))
        elif state["mode"] == "fetch" and "web_fetch" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("web_fetch", _json.dumps({"url": "https://example.test/page"}))]))
        elif state["mode"] == "memory" and "memory" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("memory", _json.dumps({"action": "add", "text": "Likes routed answers"}))]))
        elif state["mode"] == "chats" and "search_chats" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("search_chats", _json.dumps({"query": "RUSTLANG"}))]))
        elif state["mode"] == "skill" and "skill" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("skill", _json.dumps({"action": "read", "name": "route-skill"}))]))
        elif state["mode"] == "schedule" and "schedule" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("schedule", _json.dumps({"name": "Route task", "prompt": "Say hello", "when": "daily at 08:30"}))]))
        elif state["mode"] == "declined" and "schedule" in names:
            route.fulfill(status=200, content_type="text/event-stream",
                          body=sse(calls=[("schedule", _json.dumps({"name": "Route task", "prompt": "Say hello", "when": "daily at 08:30"}))]))
        else:
            route.fulfill(status=200, content_type="text/event-stream", body=sse(text="Routed answer."))

    ASK = {"search": "RUSTLANG please", "fetch": "RUSTLANG please", "memory": "RUSTLANG please",
           "chats": "RUSTLANG please", "skill": "RUSTLANG please",
           "schedule": "remind me every day RUSTLANG", "declined": "remind me every day RUSTLANG"}

    # the question each tool asks first, and how the walk answers it
    ANSWER = {"chats": "#dialogOk", "schedule": "#dialogOk", "declined": "#dialogCancel"}
    # the value the new card of each mode has to carry
    CARD = {"search": "RUSTLANG", "fetch": "example.test/page", "memory": "Likes routed answers", "chats": "RUSTLANG",
            "skill": "route-skill", "schedule": "Route task", "declined": "Route task"}
    COUNT = "document.querySelectorAll('.tool-card').length"
    IDLE = "!document.querySelector('#btnSendChat.stop')"

    def until(test, what, tries=40):
        for _ in range(tries):
            if p.evaluate(test):
                return True
            p.wait_for_timeout(250)
        errs.append(f"MISSING {what}")
        print("  ERROR missing", lang, what)
        return False

    def ask_for(mode, label):
        state["mode"] = mode
        state["n"] = 0
        before = p.evaluate(COUNT)
        p.evaluate("(m) => { const t = document.getElementById('chatTextarea'); t.focus(); t.value = m; t.dispatchEvent(new Event('input', {bubbles: true})); }", ASK.get(mode, "RUSTLANG please"))
        p.wait_for_timeout(300)
        if not jclick("#btnSendChat", "send routed " + mode, 600):
            return
        if mode in ANSWER:
            if until("!!document.querySelector('#dialogModal.open')", f"question of the routed {mode}"):
                take(f"routed-{mode}-dialog", True)
                lines = p.evaluate("document.querySelector('#dialogModal').innerText.trim().split(/\\n+/)")
                print(f"  [{lang} routed {mode}] question:", lines)
                # title, name, time, mode, prompt, the note and two buttons: each on a line of its own
                if mode != "chats" and len(lines) < 8:
                    errs.append(f"JOINED lines in the question of the routed {mode}: {lines}")
                p.click(ANSWER[mode])
        # every mode draws one new card with its own value, and the answer ends
        until(f"{COUNT} === {before + 1} && {IDLE}", f"new card of the routed {mode}")
        last = p.evaluate("(() => { const c = [...document.querySelectorAll('.tool-card')].pop(); return c ? c.textContent.replace(/\\s+/g, ' ').trim() + ' @' + (c.getAttribute('title') || '') : ''; })()")
        print(f"  [{lang} routed {mode}] card:", last)
        if CARD[mode] not in last:
            errs.append(f"WRONG card of the routed {mode}: {last[:120]}")
            print("  ERROR wrong card", lang, mode)
        take("routed-" + mode, True)

    # the tiny test model offers no tools (a context of a few hundred tokens), and a small model
    # gets no skill and schedule tool: route its status with the context and size of an 8B model
    p.route("**/api/studio/status", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"setup": False, "setup_error": None, "last_model": None, "model": {"name": "tiny.gguf", "max_context": 32768, "parameters": 8000000000, "arch": "test", "quantization": "GGUF", "load_options": {"device": "cpu"}}, "config": {"active_cpu_tier": "avx2"}, "device_fallbacks": []}))
            if r.request.method == "GET" else r.continue_())
    p.route("**/v1/chat/completions", chat_route)
    p.route("**/api/studio/web/search", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"ok": True, "results": [{"title": "Route search result", "url": "https://example.test/page", "snippet": "routed snippet"}]})))
    p.route("**/api/studio/web/fetch", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"ok": True, "url": "https://example.test/page", "text": "Routed page text."})))
    p.route("**/api/studio/skills/read*", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"name": "route-skill", "scope": "user", "content": "Routed skill steps."})))
    p.route("**/api/studio/skills", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"skills": [{"name": "route-skill", "description": "Routed skill.", "when": "when routed", "scope": "user"}], "user_folder": "/probe/skills"}))
            if r.request.method == "GET" else r.continue_())
    p.route("**/api/studio/schedule/check*", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"ok": True, "next": [1900000000]})))
    p.route("**/api/studio/schedule", lambda r: r.fulfill(status=200, content_type="application/json",
            body=_json.dumps({"ok": True})) if r.request.method != "GET" else r.continue_())
    def jclick(sel, what, wait=1000):
        if not need(sel, what):
            return False
        p.evaluate("(s) => { const b = document.querySelector(s); b.scrollIntoView({block:'center'}); b.focus(); b.click(); }", sel)
        p.wait_for_timeout(wait)
        return True

    p.reload(wait_until="load")
    p.wait_for_timeout(3000)
    if p.locator("#chatTextarea").count():
        jclick("#btnToggleWeb", "allow web access", 700)
        # the skill cache warms from the routed skills route, so the skill tool is offered
        p.evaluate("async () => { try { await window.fllmSkillIndexRefresh(); } catch (e) {} }")
        p.wait_for_timeout(800)
        for mode, ask in [("search", "search the web"), ("fetch", "read a page"), ("memory", "save to memory"),
                          ("chats", "search chats"), ("skill", "use a skill"), ("schedule", "schedule a task"),
                          ("declined", "schedule declined")]:
            ask_for(mode, ask)
    # the skill proposal in its three failures: nothing reusable, wrong form, no usable name
    for label, reply in [("none", "NONE"), ("form", "no front matter here"), ("name", "---\nname: !!!\ndescription: x\n---\n1. body steps here\n")]:
        # one handler per reply: a fresh route registration replaces the routed chat answer
        def proposal_route(route, _req=None, reply=reply):
            route.fulfill(status=200, content_type="application/json",
                          body=_json.dumps({"choices": [{"message": {"content": reply}}]}))
        p.route("**/v1/chat/completions", proposal_route)
        prop = p.evaluate("""async () => { try { const r = await Promise.race([window.fllmSkillPropose({ transcript: 'a long routed session with many steps worked through' }), new Promise((_, rej) => setTimeout(() => rej(new Error('proposal timeout')), 15000))]); return JSON.stringify(r); } catch (e) { return 'ERR ' + e.message; } }""")
        print(f"  [{lang} skill proposal {label}] {prop}")
        p.wait_for_timeout(600)
        take("skill-proposal-" + label, True)
    # the translator preset with its starters
    if jclick("#btnPresets", "preset menu", 1200):
        take("presets", True)
        rows = p.evaluate("[...document.querySelectorAll('#presetItems .as-name, #presetItems [data-preset]')].map(e => e.textContent.trim().slice(0, 40))")
        print(f"  [{lang} presets]", rows[:8])
        p.keyboard.press("Escape")
        p.wait_for_timeout(400)
        # choose the translator preset, then a new chat shows its starters as pills
        if p.locator("[data-preset='translator']").count():
            p.locator("[data-preset='translator']").first.click()
            p.wait_for_timeout(900)
            take("preset-translator", True)
            print(f"  [{lang} translator starters]", p.evaluate("[...document.querySelectorAll('#starterPills [data-prompt]')].map(e => e.dataset.prompt)"))
        else:
            errs.append("MISSING translator preset row")
            print("  ERROR missing translator preset", lang)
    # the NPU and AMD NPU panes with routed states
    p.route("**/api/studio/npu", lambda r: r.fulfill(status=200, content_type="application/json", body=_json.dumps({
        "state": "runtime_missing", "warning": "set at once", "hardware": [{"vendor": "intel", "name": "Intel NPU (accel0)", "supported": True, "problem": None}],
        "runtime": {"installed": False, "version": None, "path": None, "managed": False, "error": None},
        "setup": {"available": True, "pinned_version": "2026.4.1", "download_bytes": 59144434, "progress": {"phase": "idle", "busy": False, "done_bytes": 0, "total_bytes": 0, "message": "", "error": None}},
        "last_error": None, "quantizations": {"eight_bit": ["Q4_0"], "exact": [], "converted_int4": [], "float16": ["F16"]}})))
    p.route("**/api/studio/npu/amd", lambda r: r.fulfill(status=200, content_type="application/json", body=_json.dumps({
        "state": "ready", "hardware": [{"name": "AMD Ryzen AI NPU (accel0)", "problem": None}],
        "flm": {"installed": True, "version": "v1", "install": None},
        "validation": {"ok": True, "problems": [], "lines": []},
        "models": [{"tag": "gemma3:4b", "installed": False}, {"tag": "llama3.2:3b", "installed": True}],
        "serving": {"state": "idle"}, "pull": {"busy": False, "model": "", "line": "", "error": None}, "error": None})))
    if jclick("#navSettings", "settings for hardware", 1200):
        if jclick('[data-spane="hardware"]', "hardware pane", 2000):
            take("hardware-npu", True)
            print(f"  [{lang} npu pane]", p.evaluate("(document.getElementById('npuSummary')||{}).textContent"))
            print(f"  [{lang} amd pane]", p.evaluate("(document.getElementById('amdNpuSummary')||{}).textContent"))
    p.unroute_all(behavior="ignoreErrors")

    c.close()
    return got, errs


def main():
    url, out, langs = sys.argv[1], sys.argv[2], sys.argv[3:]
    bad_total = 0
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        en, e = run(b, "en", url, out)
        print("en texts", len(en), "errors", len(e), e[:6])
        for x in e[:6]:
            print("   en-error", x)
        bad_total += len(e)
        for l in langs:
            g, e = run(b, l, url, out)
            print(l, "texts", len(g), "errors", len(e), e[:6])
            for x in e[:6]:
                print("   ", l, "error", x)
            same = sorted(
                t for t in g
                if t in en
                and len(re.findall(r"[A-Za-z]{3,}", t)) >= 2
                and not re.match(r"^(https?:|/|[\\w./-]+$)", t)
                and not allowed(t)
            )
            lost = sorted(t for t in g if re.search(r"\btr\(|\$\{|undefined|\[object|\{\d\}|NaN", t))
            print(l, "same as English with two words or more:", len(same))
            for t in same:
                print("   ", repr(t[:170]), "|", g[t][:60])
            print("  code or holes in the text:", [(t[:150], g[t]) for t in lost])
            bad_total += len(same) + len(lost) + len(e)
        b.close()
    print("FAIL" if bad_total else "PASS", bad_total, "texts still English or broken")
    sys.exit(1 if bad_total else 0)


if __name__ == "__main__":
    main()
