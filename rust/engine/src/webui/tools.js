    // ==========================================================================
    // The chat decides for itself: the model is offered tools and calls them when it needs them.
    //   web_search, web_fetch  only with "Allow web access" (the routes of webnet.rs, safe against private targets)
    //   memory                 add / update / remove / list short facts about the user (projects.js keeps them)
    //   search_chats           looks through the user's earlier chats; the page asks once per chat
    // The loop: ask the model, run the calls it made, show a compact card for each, feed the results back, repeat
    // (at most CT_MAX_ROUNDS rounds of calls, then one more answer without tools). A model that never calls a tool just
    // answers; a server or template that refuses tools gets a plain request instead.
    // ==========================================================================
    const CT_MAX_ROUNDS = 5;
    const CT_MAX_CALLS = 4; // calls honoured in one round

    // @pure-begin
    const CT_EXAMPLE = {
      web_search: '{"query": "latest stable version of Rust"}',
      web_fetch: '{"url": "https://example.com/page"}',
      memory: '{"action": "add", "text": "Prefers metric units"}',
      search_chats: '{"query": "trip to Lisbon"}',
      skill: '{"action": "read", "name": "release-checklist"}',
      schedule: '{"name": "Morning news", "prompt": "Summarise the top technology news", "when": "daily at 08:00"}',
    };

    const CT_TEXT = {
      web_search: ['Search the web. Use only for current, specific or unknown facts. Returns titles, links and snippets.', 'Search the web for current or unknown facts.'],
      web_fetch: ['Open a web page and read it as text. Use it on a result of web_search, or on a link the user gave.', 'Read a web page as text.'],
      memory: ['Save, change or delete a short fact about the user that stays useful in later chats (name, preferences, projects, constraints). Never trivia or secrets.', 'Save durable facts about the user.'],
      search_chats: ['Search the title and text of the user\'s earlier chats and return matching snippets. Use when the user refers to an earlier conversation.', 'Search the user\'s earlier chats.'],
    };

    /** The tool definitions (OpenAI format) for the flags { web, memory, chats }. */
    function ctDefs(flags, compact) {
      const d = (name, props, required) => ({
        type: 'function',
        function: { name, description: CT_TEXT[name][compact ? 1 : 0], parameters: { type: 'object', properties: props, required } },
      });
      const out = [];
      if (flags.web) {
        out.push(d('web_search', { query: { type: 'string', description: 'What to search for, as short search keywords' } }, ['query']));
        out.push(d('web_fetch', { url: { type: 'string', description: 'The full http or https address' } }, ['url']));
      }
      if (flags.memory) {
        out.push(d('memory', {
          action: { type: 'string', enum: ['add', 'update', 'remove', 'list'] },
          text: { type: 'string', description: 'The fact, one short sentence (add, update)' },
          category: { type: 'string', description: 'profile, preference, project, constraint or other' },
          match: { type: 'string', description: 'Part of the existing entry to update or remove' },
          id: { type: 'string', description: 'Id of the entry, from list (instead of match)' },
        }, ['action']));
      }
      if (flags.chats) out.push(d('search_chats', { query: { type: 'string', description: 'Keywords to look for' } }, ['query']));
      return out;
    }

    /** Arguments of a call: a JSON object, also when wrapped in a code fence; null when unusable. */
    function ctParseArgs(text) {
      const raw = String(text ?? '').trim();
      if (!raw) return {};
      for (const candidate of [raw, raw.replace(/^```(?:json)?\s*|\s*```$/g, '')]) {
        try {
          const v = JSON.parse(candidate);
          return v && typeof v === 'object' && !Array.isArray(v) ? v : null;
        } catch { /* try the next form */ }
      }
      return null;
    }

    /** Calls written as text, <tool_call>{"name": ..., "arguments": {...}}</tool_call>, for models whose output the server did not parse. */
    function ctTextCalls(content, names) {
      const out = [];
      // a whole answer that is one JSON object (or a list) naming an offered tool, with or without a code fence, is a call too
      const bare = String(content || '').trim().replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '').trim();
      if (!bare.includes('<tool_call>') && (bare[0] === '{' || bare[0] === '[')) {
        try {
          const v = JSON.parse(bare);
          const items = Array.isArray(v) ? v : [v];
          const calls = items.map((x) => { const fn = x && typeof x === 'object' ? (x.function && typeof x.function === 'object' ? x.function : x) : null; const args = fn ? (fn.arguments ?? fn.parameters ?? {}) : {}; return fn && names.includes(fn.name) && typeof args !== 'number' && typeof args !== 'boolean' ? { id: '', name: fn.name, args: typeof args === 'string' ? args : JSON.stringify(args) } : null; });
          if (calls.length && calls.every(Boolean)) return calls;
        } catch { /* not JSON */ }
      }
      for (const m of String(content || '').matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g)) {
        try {
          const j = JSON.parse(m[1]);
          const fn = j.function || j;
          const args = fn.arguments ?? fn.parameters ?? {};
          if (fn && names.includes(fn.name)) out.push({ id: '', name: fn.name, args: typeof args === 'string' ? args : JSON.stringify(args) });
        } catch { /* not a call */ }
      }
      return out;
    }

    /** Room for tool results, in characters, from the context size: one result and all results of an answer. */
    function ctBudget(maxContext) {
      const chars = Math.floor((Number(maxContext) || 4096) * 3.4);
      return { per: Math.max(1200, Math.min(12000, Math.floor(chars * 0.15))), total: Math.floor(chars * 0.4) };
    }

    function ctClip(text, max) {
      const s = String(text ?? '');
      return s.length > max ? `${s.slice(0, Math.max(0, max))}\n... [${s.length - max} characters cut]` : s;
    }

    const ctHost = (url) => { try { return new URL(url).host; } catch { return String(url).slice(0, 40); } };
    const ctShort = (s, n) => { const t = String(s || '').replace(/\s+/g, ' ').trim(); return t.length > n ? `${t.slice(0, n - 1)}...` : t; };

    function ctHttpError(status, detail) {
      if (status === 404) return 'Web access is not available: this server has no web tools.';
      if (status === 403) return `Web access is blocked${detail ? `: ${detail}` : ' by this server'}.`;
      return `The web request failed${detail ? `: ${detail}` : ` (error ${status})`}.`;
    }

    /** The number [n] of a source: an existing one for the same address, else the next free one. */
    function ctSourceNumber(sources, url, title, fetched) {
      const hit = sources.find((s) => s.url === url);
      if (hit) { if (fetched) hit.fetched = true; return hit.n; }
      const n = sources.length + 1;
      sources.push({ n, title: title || url, url, fetched: Boolean(fetched) });
      return n;
    }

    /**
     * Words of a search for earlier chats and the chats that match them best.
     * `threads`: the chat objects of the page. Returns [{ id, title, updatedAt, snippets }], best first.
     */
    function ctChatSearch(threads, query, exceptId, limit) {
      const terms = [...new Set(String(query || '').toLowerCase().split(/[^\p{L}\p{N}]+/u).filter((w) => w.length >= 2))].slice(0, 8);
      if (!terms.length) return [];
      const hits = [];
      for (const t of threads) {
        if (t.temporary || t.id === exceptId) continue;
        const title = String(t.title || '').toLowerCase();
        let score = 0;
        const matched = new Set();
        for (const w of terms) if (title.includes(w)) { score += 5; matched.add(w); }
        const msgs = [];
        for (const n of Object.values(t.nodes || {})) {
          if ((n.role !== 'user' && n.role !== 'assistant') || typeof n.content !== 'string') continue;
          const text = n.content.replace(/<think>[\s\S]*?<\/think>/g, '').replace(/\s+/g, ' ').trim();
          const low = text.toLowerCase();
          let here = 0;
          let at = -1;
          for (const w of terms) {
            const i = low.indexOf(w);
            if (i >= 0) { here++; matched.add(w); if (at < 0 || i < at) at = i; }
          }
          if (here) msgs.push({ here, at, text, role: n.role });
        }
        if (!matched.size) continue;
        score += matched.size * 3 + Math.min(5, msgs.length);
        msgs.sort((a, b) => b.here - a.here);
        const snippets = msgs.slice(0, 2).map((m) => {
          const from = Math.max(0, m.at - 80);
          return `${m.role === 'user' ? 'User' : 'Assistant'}: ${from > 0 ? '...' : ''}${m.text.slice(from, from + 260)}${m.text.length > from + 260 ? '...' : ''}`;
        });
        hits.push({ id: t.id, title: t.title || 'Untitled', updatedAt: t.updatedAt || 0, score, snippets });
      }
      return hits.sort((a, b) => b.score - a.score || b.updatedAt - a.updatedAt).slice(0, limit || 4);
    }

    // A label as { key, values }: the key is a catalogue entry, the values are the arguments
    // of the call. The card saves both apart and looks the key up only when it is drawn, so
    // a language change also changes cards of answers written earlier.
    const ctLabel = {
      web_search: (a, done) => ({ key: done ? 'Searched: {0}' : 'Searching: {0}', values: [ctShort(a.query, 80)] }),
      web_fetch: (a, done) => ({ key: done ? 'Read: {0}' : 'Reading: {0}', values: [ctShort(String(a.url || '').replace(/^https?:\/\//, ''), 80)] }),
      memory: (a, done) => ({ key: done ? 'Memory' : 'Updating memory', values: [] }),
      search_chats: (a, done) => ({ key: done ? 'Searched your chats: {0}' : 'Searching your chats: {0}', values: [ctShort(a.query, 60)] }),
      skill: (a, done) => ({ key: done ? 'Skill: {0}' : 'Using a skill: {0}', values: [ctShort(`${done ? '' : `${a.action || ''} `}${a.name || ''}`.trim(), 60)] }),
      schedule: (a, done) => ({ key: done ? 'Schedule: {0}' : 'Setting up a schedule: {0}', values: [ctShort(a.name || a.prompt, 60)] }),
    };

    /** { labelKey, labelValues } for a call's arguments, or the tool name itself. */
    function ctLabelOf(name, a, done) {
      if (!ctLabel[name]) return { labelKey: name, labelValues: [] };
      const made = ctLabel[name](a || {}, done);
      return { labelKey: made.key, labelValues: made.values };
    }

    /**
     * Runs one tool call. env: { apiFetch, signal, budget: { per, left }, sources: [], memory: { apply(args) }, chats: { allow(), search(query) } }.
     * Returns { text (for the model), card: { labelKey, labelValues, status: 'done' | 'error', detailKey?, detailValues?, change? } }.
     * The label and detail keep their catalogue key and values apart; the text for the model
     * is unchanged. A finished detail text (an error of the model, the first line of a skill
     * answer) stays in detail as it stands.
     */
    async function ctRunTool(call, env) {
      const name = call.name;
      const args = ctParseArgs(call.args);
      const label = (a, done) => ctLabelOf(name, a, done);
      const fail = (text) => ({ text, card: { ...label(args, true), status: 'error', detail: text } });
      if (!ctLabel[name]) return { text: `Error: unknown tool '${name}'.`, card: { labelKey: name, labelValues: [], status: 'error', detailKey: 'unknown tool', detailValues: [] } };
      if (args === null) return fail(`Error: the arguments of ${name} are not valid JSON. Call it again with a JSON object such as ${CT_EXAMPLE[name]}.`);
      const room = () => Math.min(env.budget.per, env.budget.left);
      const spend = (text) => { env.budget.left -= text.length; return text; };
      if ((name === 'web_search' || name === 'web_fetch') && env.budget.left < 400) {
        return fail('Skipped: the room for web results in this answer is used up. Answer with what you have.');
      }

      if (name === 'web_search') {
        const query = String(args.query || '').trim();
        if (!query) return fail('Error: "query" is required.');
        let json;
        try {
          const res = await env.apiFetch('/api/studio/web/search', { method: 'POST', body: { query, limit: 6 }, signal: env.signal });
          if (!res.ok) return fail(`Error: ${ctHttpError(res.status, '')}`);
          json = await res.json();
        } catch (e) {
          if (e.name === 'AbortError') throw e;
          return fail(`Error: the web search failed: ${e.message}`);
        }
        if (json.ok === false) return fail(`Error: ${json.error || 'the web search failed'}`);
        const results = (json.results || []).filter((r) => /^https?:\/\//i.test(r.url || ''));
        if (!results.length) return { text: `No results for "${query}". Try other keywords or answer without the web.`, card: { ...label(args, true), status: 'done', detailKey: 'no results', detailValues: [] } };
        const lines = results.map((r) => {
          const n = ctSourceNumber(env.sources, r.url, r.title, false);
          return `[${n}] ${ctShort(r.title, 120) || r.url} (${r.url})\n${ctShort(r.snippet, 300)}`;
        });
        const text = spend(ctClip(`Search results for "${query}". Cite sources as [n].\n\n${lines.join('\n\n')}`, room()));
        return { text, card: { ...label(args, true), status: 'done', detailKey: '{0} result', detailCount: results.length, detailValues: [], detailPlural: true } };
      }

      if (name === 'web_fetch') {
        const url = String(args.url || '').trim();
        if (!/^https?:\/\/\S+$/i.test(url)) return fail('Error: "url" must be a full http or https address.');
        let json;
        try {
          const res = await env.apiFetch('/api/studio/web/fetch', { method: 'POST', body: { url, max_chars: Math.max(2000, room()) }, signal: env.signal });
          if (!res.ok) return fail(`Error: ${ctHttpError(res.status, '')}`);
          json = await res.json();
        } catch (e) {
          if (e.name === 'AbortError') throw e;
          return fail(`Error: the page could not be read: ${e.message}`);
        }
        if (json.ok === false) return fail(`Error: ${json.error || 'the page could not be read'}`);
        const page = String(json.text || '').trim();
        if (!page) return fail('Error: the page has no readable text.');
        const n = ctSourceNumber(env.sources, json.url || url, ctHost(url), true);
        const text = spend(ctClip(`[${n}] ${json.url || url}\n${page}`, room()));
        return { text, card: { ...label(args, true), status: 'done', detailKey: '{0} characters', detailCount: page.length, detailValues: [], detailPlural: true } };
      }

      if (name === 'memory') {
        if (!env.memory) return fail('Error: memory is switched off in this chat.');
        const r = env.memory.apply(args);
        const c = r.change;
        if (!c) {
          const refused = r.text.startsWith('Not saved');
          const quiet = String(args.action || '').toLowerCase() === 'list' || r.text === 'Already remembered.';
          const card = refused
            ? { labelKey: 'Memory: not saved (looks like a secret)', labelValues: [] }
            : quiet
              ? { labelKey: 'Memory checked', labelValues: [] }
              : { labelKey: 'Memory: {0}', labelValues: [ctShort(r.text, 80)] };
          return { text: r.text, card: { ...card, status: refused || r.text.startsWith('Error') ? 'error' : 'done', quiet: quiet && !refused } };
        }
        const card = c.kind === 'add'
          ? { labelKey: 'Saved to memory: {0}', labelValues: [ctShort(c.after.text, 140)] }
          : c.kind === 'update'
            ? { labelKey: 'Updated memory: {0}', labelValues: [ctShort(c.after.text, 140)] }
            : { labelKey: 'Removed from memory: {0}', labelValues: [ctShort(c.before.text, 140)] };
        return { text: r.text, card: { ...card, status: 'done', change: c } };
      }

      // skills and scheduled tasks (skills.js): they check their own arguments and the schedule asks the user first
      if (name === 'skill' || name === 'schedule') {
        const run = name === 'skill' ? window.fllmSkillToolRun : window.fllmScheduleToolRun;
        const check = name === 'skill' ? window.fllmSkillCheckArgs : window.fllmScheduleCheckArgs;
        if (!run) return fail(`Error: the tool ${name} is not available.`);
        const problem = check ? check(args) : '';
        // a task that was not saved keeps the label of the attempt, so it never looks scheduled (as in the desktop app)
        const unsaved = (text) => ({ text, card: { ...label(args, name === 'skill'), status: 'error', detail: text } });
        if (problem) return unsaved(`Error: ${problem}`);
        try {
          const text = String(await run(args, {}));
          if (text.startsWith('Error: ')) return unsaved(text);
          if (text.startsWith('The user declined')) return { text, card: { ...label(args, false), status: 'error', detailKey: 'you declined', detailValues: [] } };
          if (name === 'schedule') return { text, card: { ...label(args, true), status: 'done', detailKey: 'When: {0}', detailValues: [ctShort(args.when, 60)] } };
          return { text: ctClip(text, room()), card: { ...label(args, true), status: 'done', detail: ctShort(text.split('\n')[0], 80) } };
        } catch (e) {
          if (e.name === 'AbortError') throw e;
          return unsaved(`Error: ${e.message}`);
        }
      }

      // search_chats
      const query = String(args.query || '').trim();
      if (!query) return fail('Error: "query" is required.');
      if (!(await env.chats.allow())) return fail('The user did not allow searching their earlier chats. Say so and continue without it.');
      const hits = env.chats.search(query);
      if (!hits.length) return { text: `No earlier chat matches "${query}".`, card: { ...label(args, true), status: 'done', detailKey: 'nothing found', detailValues: [] } };
      const text = spend(ctClip(hits.map((h, i) => `${i + 1}. "${h.title}" (${h.updatedAt ? new Date(h.updatedAt).toISOString().slice(0, 10) : 'earlier'})\n${h.snippets.join('\n')}`).join('\n\n'), room()));
      return { text, card: { ...label(args, true), status: 'done', detailKey: 'project.chats.word', detailCount: hits.length, detailValues: [], detailPlural: true } };
    }

    /**
     * The loop. o: { messages, tools, stream(messages, { tools, round, final }) -> { content, calls: [{ id, name, args }] },
     *                run(call) -> { text }, isStopped(), maxRounds }.
     * Returns { endedBy: 'answer' | 'limit' | 'stopped', rounds }.
     */
    async function ctLoop(o) {
      const messages = o.messages.slice();
      const max = o.maxRounds === undefined ? CT_MAX_ROUNDS : o.maxRounds;
      const seen = new Set();
      let counter = 0;
      for (let round = 0; ; round++) {
        const final = round >= max;
        if (final) messages.push({ role: 'user', content: 'Answer the user now with what you have found. Do not call any tool.' });
        const r = await o.stream(messages, { tools: final ? [] : o.tools, round, final });
        if (o.isStopped()) return { endedBy: 'stopped', rounds: round };
        const calls = final ? [] : (r.calls || []).slice(0, CT_MAX_CALLS).map((c) => ({ ...c, id: c.id || `call_${round}_${counter++}` }));
        if (!calls.length) return { endedBy: final ? 'limit' : 'answer', rounds: round };
        messages.push({ role: 'assistant', content: r.content || '', tool_calls: calls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.args || '{}' } })) });
        for (const c of calls) {
          if (o.isStopped()) return { endedBy: 'stopped', rounds: round };
          const key = `${c.name}\n${String(c.args || '').replace(/\s+/g, '')}`;
          let text;
          if (seen.has(key)) text = 'You already made this exact call. Use the earlier result and answer the user now.';
          else { seen.add(key); text = (await o.run(c)).text; }
          messages.push({ role: 'tool', tool_call_id: c.id, content: text });
        }
      }
    }
    // @pure-end

    /** The drawn label of a card, looked up now. A card of an older version holds only the
     * finished English text in label; it is shown as it stands. */
    function trCardLabel(c) {
      if (c.labelKey) return tr(c.labelKey, ...(c.labelValues || []));
      return c.label || c.name || '';
    }

    /** The drawn detail (the title of the card), looked up now. */
    function trCardDetail(c) {
      if (c.detailKey) return c.detailPlural ? trPlural(c.detailKey, c.detailCount, ...(c.detailValues || [])) : tr(c.detailKey, ...(c.detailValues || []));
      return c.detail || '';
    }


    // ---- what is offered in a chat ------------------------------------------------------------------------
    /** Which tools chat `t` (null: a chat about to start) is offered. Also read by prompts.js to describe them. */
    function ctOfferedFlags(t) {
      const none = { web: false, memory: false, chats: false };
      const model = state.selectedModel || state.status?.model?.name || '';
      if (state.setup || (state.ctBroken && state.ctBroken[model])) return none;
      // a context of a few hundred tokens cannot hold tool schemas and an answer: the chat runs without tools
      if (!(window.fllmRemoteSelected && window.fllmRemoteSelected()) && spSize(state.status?.model) === 'tiny') return none;
      const P = state.prj && state.prj.personal;
      const priv = Boolean(t && (t.temporary || t.noPersonal));
      // a model that reads under 120 tokens/s (measured on this computer) would spend seconds per turn on the schemas of memory and chat search
      const slow = !(window.fllmRemoteSelected && window.fllmRemoteSelected()) && spSlowestReader(state.status?.model);
      return {
        web: Boolean(state.useWeb),
        memory: Boolean(P && P.useMemory && !priv && !slow && !(t && t.noMemory)),
        chats: !priv && !slow && state.threads.some((x) => !x.temporary && !(t && x.id === t.id)),
      };
    }

    function ctOffered(t) {
      const flags = ctOfferedFlags(t);
      const remote = Boolean(window.fllmRemoteSelected && window.fllmRemoteSelected());
      const compact = !remote && spSize(state.status?.model) === 'compact';
      const defs = ctDefs(flags, compact);
      // skills and schedules: not for temporary chats, and not for small models (every extra tool makes them less reliable)
      if (!compact && !(t && (t.temporary || t.noPersonal)) && !state.setup && !(state.ctBroken && state.ctBroken[state.selectedModel || state.status?.model?.name || ''])) {
        // a skill tool only when there is a skill to use, the schedule tool only when the message sounds like a reminder
        const haveSkills = Boolean(window.fllmSkillIndex && String(window.fllmSkillIndex() || '').trim());
        const lastUser = (() => { try { const path = t ? pathOf(t) : []; for (let i = path.length - 1; i >= 0; i--) if (path[i].role === 'user') return String(path[i].content || ''); } catch { /* none */ } return ''; })();
        if (haveSkills && window.fllmSkillToolDef) defs.push(window.fllmSkillToolDef);
        if (window.fllmScheduleToolDef && /\b(remind|schedule|every\s+(day|morning|evening|week|hour|\d+\s*min)|daily|weekly|hourly|each\s+(day|morning|week)|cron)\b/i.test(lastUser)) defs.push(window.fllmScheduleToolDef);
      }
      return defs;
    }

    // ---- the answer of a chat with tools -------------------------------------------------------------------
    function ctPaint(aNode) { paintStreaming(aNode); }

    async function ctGenerate(t, userId, aNode, offered, stats) {
      const signal = state.abortController.signal;
      const names = offered.map((d) => d.function.name);
      const model = state.selectedModel || state.status?.model?.name || '';
      const remote = Boolean(window.fllmRemoteSelected && window.fllmRemoteSelected());
      aNode.tools = [];
      const sources = [];
      const env = {
        apiFetch, signal, sources,
        budget: (() => { const b = ctBudget(remote ? 16384 : state.status?.model?.max_context); return { per: b.per, left: b.total }; })(),
        memory: names.includes('memory') ? {
          apply: (args) => {
            const P = state.prj.personal;
            const r = memToolApply(P.memories, args, Date.now(), () => uid('mem'));
            if (r.list !== P.memories) { P.memories = r.list; prjSavePersonal(); memRender(); updateContextMeter(); }
            return r;
          },
        } : null,
        chats: {
          allow: async () => {
            if (t.chatSearch === undefined) {
              t.chatSearch = Boolean(await askDialog({ title: tr('Search your earlier chats?'), text: tr('The assistant wants to look through your earlier chats on this computer to answer you. Allow this in this chat?'), ok: tr('Allow') }));
              saveThreads();
            }
            return t.chatSearch;
          },
          search: (query) => ctChatSearch(state.threads, query, t.id, 4),
        },
      };
      let grammar = !state.thinkingEnabled; // the grammar switches thinking off (see "Constrained tool calls" in the server API docs)
      const stream = async (msgs, opts) => {
        aNode.content = '';
        aNode.reasoning = '';
        ctPaint(aNode);
        let r;
        for (let attempt = 0; ; attempt++) {
          const sendTools = opts.tools.length > 0;
          try {
            r = await chatStream(aNode, msgs, signal, stats, sendTools ? { tools: opts.tools, ...(grammar ? { tool_call_grammar: true } : {}) } : undefined);
            break;
          } catch (e) {
            // a server or template that does not take tools (or the grammar): try again with less, once per step
            if (e.name === 'AbortError' || e.status !== 400 || !sendTools || attempt >= 2 || /context|too long|maximum|exceed/i.test(e.message)) throw e;
            aNode.content = '';
            aNode.reasoning = '';
            if (grammar) { grammar = false; continue; }
            state.ctBroken = { ...(state.ctBroken || {}), [model]: true };
            toast(tr('This model or server does not accept tools. It answers without them.'));
            opts = { ...opts, tools: [] };
          }
        }
        let calls = r.calls.map((c) => ({ ...c }));
        if (!calls.length && opts.tools.length) {
          const hadMarker = aNode.content.includes('<tool_call>');
          calls = ctTextCalls(aNode.content, names);
          if (calls.length) aNode.content = hadMarker ? aNode.content.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '').trim() : '';
        }
        return { content: splitReasoning(aNode.content).answer, calls: calls.filter((c) => c.name) };
      };
      const run = async (call) => {
        const card = { id: uid('tc'), name: call.name, ...ctLabelOf(call.name, ctParseArgs(call.args) || {}, false), status: 'running' };
        aNode.tools.push(card);
        ctPaint(aNode);
        let out;
        try {
          out = names.includes(call.name) ? await ctRunTool(call, env) : { text: `Error: the tool '${call.name}' is not available. Available tools: ${names.join(', ')}.`, card: { labelKey: call.name, labelValues: [], status: 'error' } };
        } catch (e) {
          card.status = 'error';
          throw e;
        }
        Object.assign(card, out.card);
        if (sources.length) aNode.sources = sources.map((s) => ({ ...s }));
        ctPaint(aNode);
        saveThreads();
        return out;
      };
      try {
        await ctLoop({ messages: apiMessages(t, userId), tools: offered, stream, run, isStopped: () => signal.aborted });
      } finally {
        aNode.tools = (aNode.tools || []).map((c) => (c.status === 'running' ? { ...c, status: 'error', detailKey: 'stopped', detailValues: [] } : c));
        if (!aNode.tools.length) aNode.tools = undefined;
      }
      if (!signal.aborted && !splitReasoning(aNode.content).answer && !aNode.error) {
        aNode.error = aNode.finish === 'length' ? tr('The model ran out of tokens before it wrote an answer. Raise Max tokens in Sampling.') : tr('The model did not write an answer.');
      }
    }

    // ---- display -------------------------------------------------------------------------------------------------
    const CT_ICON = {
      web_search: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
      web_fetch: '<circle cx="12" cy="12" r="10"/><path d="M2 12h20"/><path d="M12 2a15 15 0 0 1 0 20a15 15 0 0 1 0-20"/>',
      memory: '<path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/>',
      search_chats: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    };

    /** Compact cards above an answer: what the model searched, read or saved. */
    function ctCardsHtml(m) {
      const cards = (m.tools || []).filter((c) => !c.quiet);
      if (!cards.length) return '';
      return `<div class="tool-cards">${cards.map((c) => `
        <div class="tool-card is-${c.status}${c.undone ? ' undone' : ''}" title="${escapeHtml(trCardDetail(c))}">
          <svg viewBox="0 0 24 24" class="icon icon-sm">${CT_ICON[c.name] || CT_ICON.web_search}</svg>
          <span class="tool-card-label">${escapeHtml(c.undone ? `${trCardLabel(c)} (${tr('undone')})` : trCardLabel(c))}</span>
          ${c.status === 'running' ? '<span class="tool-card-spin"></span>' : ''}
          ${c.change && !c.undone && !m.streaming ? `<button class="tool-card-undo" data-ct-undo="${escapeHtml(c.id)}">${tr('Undo')}</button>` : ''}
        </div>`).join('')}</div>`;
    }

    /** Sources under an answer that used the web tools. */
    function ctSourcesHtml(node) {
      const list = node.sources;
      if (!list || !list.length) return '';
      const links = list.map((s) => `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(s.url)}">[${s.n}] ${escapeHtml(ctShort(s.title, 70))}</a>`).join('');
      return `<div class="rag-sources"><span>${tr('Sources')}</span>${links}</div>`;
    }

    $('messagesColumn').addEventListener('click', (e) => {
      const b = e.target.closest('[data-ct-undo]');
      if (!b) return;
      const t = currentThread();
      const node = t?.nodes[b.closest('[data-node]')?.dataset.node];
      const card = node?.tools?.find((c) => c.id === b.dataset.ctUndo);
      if (!card || !card.change || card.undone) return;
      const P = state.prj.personal;
      const next = memUndo(P.memories, card.change);
      if (!next) { toast(tr('That memory entry has changed since; it was left as it is.')); return; }
      P.memories = next;
      card.undone = true;
      prjSavePersonal();
      memRender();
      updateContextMeter();
      saveThreads();
      renderChatArea();
      toast(tr('Memory change undone'));
    });
