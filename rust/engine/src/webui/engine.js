// ==========================================================================
    // Settings > Engine: the options of the engine that are not tied to one model — the caches, the order in which work is dropped,
    // telemetry — and the live controls (stop taking work, empty the cache).
    //  - the options are saved on this computer and take effect when the server starts again (the page offers to restart it)
    //  - the numbers of the caches and the drain switch are live and come from the running server
    // ==========================================================================

    (function engineSettings() {
      const nav = document.getElementById('settingsMenuNav');
      const content = document.querySelector('.settings-content-scroll');
      if (!nav || !content) return;

      const button = document.createElement('button');
      button.className = 'settings-nav-btn';
      button.dataset.spane = 'engine';
      button.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg><span>Engine</span>';
      nav.appendChild(button);

      const pane = document.createElement('div');
      pane.className = 'settings-pane';
      pane.id = 'spane-engine';
      const row = (id, title, desc, control) =>
        `<div class="app-card-item"><div class="app-item-info"><div class="app-item-title">${title}</div><div class="app-item-desc">${desc}</div></div>` +
        `<div class="app-item-actions">${control}</div></div>`;
      const select = (id, options) => `<select id="${id}" class="ui-select mono">${options.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select>`;
      const number = (id, min, width) => `<input type="number" id="${id}" class="ui-input mono" min="${min}" style="width:${width || 110}px;">`;
      const toggle = (id) => `<label class="ui-switch"><input type="checkbox" id="${id}"><span class="ui-switch-track"></span></label>`;
      pane.innerHTML =
        '<div class="app-card"><div class="app-card-title">Answers that were given before</div>' +
        row('', 'Remember identical answers', 'When the same request with temperature 0 comes again, the saved answer is returned at once instead of being computed again. Requests with a temperature above 0, with images, tools or streaming never use it.', select('engOutputCache', [['exact', 'On'], ['off', 'Off']])) +
        row('', 'Memory for saved answers', 'The cache never grows beyond this size; the oldest answers go first.', number('engCacheMb', 1) + ' <span class="app-item-desc">MB</span>') +
        row('', 'Keep answers for', 'After this time a saved answer is dropped.', number('engCacheTtl', 1) + ' <span class="app-item-desc">seconds</span>') +
        row('', 'Who shares saved answers', '“Everyone” shares one cache. “Per key and user” keeps the answers of each API key (and the user field of the request) apart; a request that has neither is not saved. Use it when several people use the server.', select('engCacheScope', [['global', 'Everyone'], ['tenant', 'Per key and user'], ['off', 'Nobody (no saving)']])) +
        '<div class="app-item-desc mono" id="engCacheStats" style="padding:8px 4px 0;font-size:11px;"></div>' +
        '<div style="display:flex;gap:8px;padding:8px 4px 0;"><button class="btn btn-ghost" id="engCacheClear">Empty the cache now</button></div>' +
        '</div>' +
        '<div class="app-card" style="margin-top:12px;"><div class="app-card-title">Speed and memory</div>' +
        row('', 'Share the start of prompts', 'Requests that begin with the same text (a system prompt, a long document) reuse the work already done for it. Turn it off if people on this server must not share anything.', toggle('engPrefixCache')) +
        row('', 'Remember the start of a conversation (Qwen3.5, Mamba, RWKV)', 'Models with recurrent layers cannot point at old work like other models, so they read the whole conversation again on every message. With this on, the server keeps a copy of the model’s state at the end of each prompt and continues from it when the next prompt starts the same way. Automatic: on. Turn it off to save memory.', toggle('engStateCache')) +
        row('', 'Memory for those copies', 'One copy of a 9B model takes about 100 MB. The oldest copy goes first when the limit is reached.', number('engStateMb', 1) + ' <span class=\"app-item-desc\">MB</span>') +
        row('', 'Compress resting state (StateTier)', 'Keeps the idle copies rounded to 8 bits, so 3 to 4 times as many fit. An answer that continues from a rounded copy can differ from one that read the whole conversation. Off (the default): the copies are exact.', toggle('engStateTier')) +
        '<div class=\"app-item-desc mono\" id=\"engStateStats\" style=\"padding:8px 4px 0;font-size:11px;\"></div>' +
        row('', 'Separate this installation', 'A text that keeps the shared prompt blocks of this server apart from those of another server. Leave it empty unless you run several.', '<input type="text" id="engPrefixSalt" class="ui-input mono" style="width:min(180px,100%);" autocomplete="off">') +
        row('', 'When memory runs out', '“Recompute” drops the work of a waiting request and does it again later (saves memory). “Move to RAM” keeps it in the main memory (faster to continue, needs RAM).', select('engPreemption', [['recompute', 'Recompute'], ['swap', 'Move to RAM']])) +
        '</div>' +
        '<div class="app-card" style="margin-top:12px;"><div class="app-card-title">Prompt blocks on disk</div>' +
        row('', 'Keep shared prompt blocks on disk', 'A folder where the work done for long shared prompts (system prompts, documents) is saved, so a restart does not have to redo it. Empty means off. Use a fast disk; the folder is never read from another program.', '<input type="text" id="engKvDir" class="ui-input mono" style="width:min(260px,100%);flex:1 1 180px;" placeholder="off (type a full folder path)" autocomplete="off">') +
        row('', 'Disk space for them', 'The oldest blocks are removed when the folder is full.', number('engKvMb', 1) + ' <span class="app-item-desc">MB</span>') +
        row('', 'Keep the most recent ones in memory', 'Blocks that were used lately are kept in the main memory as well; reading them is much faster than reading the disk. They are gone after a restart. 0 means off. Works without the folder above.', number('engKvRam', 0) + ' <span class="app-item-desc">MB</span>') +
        '<div class="app-item-desc mono" id="engKvStats" style="padding:8px 4px 0;font-size:11px;"></div>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap;padding:8px 4px 0;"><button class="btn btn-ghost" id="engKvClear">Delete the blocks on disk</button><button class="btn btn-ghost" id="engPrefixClear">Forget the shared prompts in memory</button></div>' +
        '</div>' +
        '<div class="app-card" style="margin-top:12px;"><div class="app-card-title">Telemetry</div>' +
        row('', 'Send traces to', 'The address of an OpenTelemetry collector (for example http://127.0.0.1:4318). Nothing is sent while it is empty. Only timings and sizes are sent, never the text of a conversation.', '<input type="text" id="engOtelEndpoint" class="ui-input mono" style="width:min(260px,100%);flex:1 1 180px;" placeholder="off" autocomplete="off">') +
        row('', 'Name of this server', 'How the server is called in the traces.', '<input type="text" id="engOtelService" class="ui-input mono" style="width:min(180px,100%);" autocomplete="off">') +
        '<div class="app-item-desc mono" id="engOtelStats" style="padding:8px 4px 0;font-size:11px;"></div>' +
        '</div>' +
        '<div class="app-card" style="margin-top:12px;"><div class="app-card-title">Administration</div>' +
        row('', 'Who may administer', 'This computer always may. Another computer needs an API key with the <b>Admin</b> right (Settings > Server and API). A key made for chatting never opens these controls.', '<span class="app-item-desc">Keys: Server and API</span>') +
        row('', 'Stop taking new requests', 'The server finishes what it is doing and answers new requests with “busy”. Used before a restart or an update, so nobody loses an answer. Takes effect at once.', toggle('engDrain')) +
        '</div>' +
        '<div style="display:flex;gap:10px;align-items:center;margin-top:14px;flex-wrap:wrap;">' +
        '<button class="btn btn-primary" id="engSave">Save</button>' +
        '<button class="btn btn-ghost" id="engRestart" style="display:none;">Restart the server now</button>' +
        '<button class="btn btn-ghost" id="engReset">Back to the defaults</button>' +
        '<span class="app-item-desc" id="engStatus"></span></div>';
      content.appendChild(pane);

      const el = (id) => pane.querySelector('#' + id);
      const say = (text) => { el('engStatus').textContent = text || ''; };
      const FIELDS = {
        output_cache: ['engOutputCache', 'value'], output_cache_mb: ['engCacheMb', 'value'], output_cache_ttl: ['engCacheTtl', 'value'],
        cache_scope: ['engCacheScope', 'value'], prefix_cache: ['engPrefixCache', 'checked'], prefix_salt: ['engPrefixSalt', 'value'],
        preemption: ['engPreemption', 'value'], kv_disk_dir: ['engKvDir', 'value'], kv_disk_mb: ['engKvMb', 'value'], kv_ram_mb: ['engKvRam', 'value'], state_cache: ['engStateCache', 'checked'], state_cache_mb: ['engStateMb', 'value'], state_tier: ['engStateTier', 'checked'], otel_endpoint: ['engOtelEndpoint', 'value'], otel_service: ['engOtelService', 'value'],
      };
      let defaults = {};
      let saved = {};

      function fill(values) {
        for (const [key, [id, prop]] of Object.entries(FIELDS)) el(id)[prop] = values[key] ?? defaults[key] ?? (prop === 'checked' ? false : '');
        // the custom drop-down lists follow the value on their own
      }

      function collect() {
        const body = {};
        for (const [key, [id, prop]] of Object.entries(FIELDS)) body[key] = el(id)[prop];
        return body;
      }

      async function live() {
        try {
          const res = await apiFetch('/admin/config');
          if (!res.ok) throw new Error(String(res.status));
          const data = await res.json();
          const cache = data.output_cache || {};
          el('engCacheStats').textContent = `now: ${cache.entries ?? 0} saved answers, ${formatBytes(cache.bytes || 0)} · answered from the cache ${cache.hits ?? 0} times, computed ${cache.misses ?? 0} times, ${cache.saved_prompt_tokens ?? 0} prompt tokens saved` +
            (data.coalescing ? ` · identical requests shared: ${data.coalescing.followers ?? 0}` : '');
          const t = data.telemetry || {};
          el('engOtelStats').textContent = t.enabled ? `sending traces · ${t.sent ?? 0} batches sent, ${t.dropped ?? 0} dropped` : 'telemetry is off';
          el('engDrain').checked = Boolean(data.draining);
          el('engCacheClear').disabled = false;
          el('engDrain').disabled = false;
        } catch {
          el('engCacheStats').textContent = 'Load a model to see the live numbers of the cache.';
          el('engOtelStats').textContent = '';
          el('engCacheClear').disabled = true;
          el('engDrain').disabled = true;
        }
      }

      async function liveKv() {
        try {
          const res = await apiFetch('/admin/kv-tier');
          if (!res.ok) throw new Error(String(res.status));
          const t = await res.json();
          el('engKvStats').textContent = t.enabled === false ? 'The disk copy is off.' : `now: ${t.dir ? `${formatBytes(t.used_bytes || 0)} of ${formatBytes(t.max_bytes || 0)} on disk` : 'no folder'}${t.ram_max_bytes ? ` · ${formatBytes(t.ram_used_bytes || 0)} of ${formatBytes(t.ram_max_bytes)} in memory (${t.ram_blocks ?? 0} blocks, ${t.ram_hits ?? 0} read from there)` : ''} · ${t.hits ?? 0} blocks read back, ${t.spills ?? 0} written, ${t.drops ?? 0} skipped`;
          el('engKvClear').disabled = false;
          el('engPrefixClear').disabled = false;
          try {
            const pr = await apiFetch('/admin/prefix-cache');
            const pdata = pr.ok ? await pr.json() : null;
            const st = pdata?.state_checkpoints || pdata;
            const tierLabel = st?.tier ? ` · tier=${st.tier}` : '';
            const ratioLabel = Number(st?.compression_ratio) > 0 ? ` · ${Number(st.compression_ratio).toFixed(2)}× compressed` : '';
            el('engStateStats').textContent = !st ? '' : st.enabled === false ? 'This model does not need copies of its state (or they are off).'
              : `now: ${st.entries ?? 0} copies, ${formatBytes(st.bytes || 0)}${st.budget_bytes ? ` of ${formatBytes(st.budget_bytes)}` : ''}${ratioLabel}${tierLabel} · ${st.hits ?? 0} hits`;
          } catch { el('engStateStats').textContent = ''; }
        } catch {
          el('engKvStats').textContent = 'Load a model to see the live numbers.';
          el('engKvClear').disabled = true;
          el('engPrefixClear').disabled = true;
        }
      }

      async function load() {
        try {
          const res = await apiFetch('/api/studio/engine');
          const data = await res.json();
          defaults = data.defaults || {};
          saved = data.values || {};
          fill(saved);
          const env = data.set_by_environment || [];
          say(env.length ? `Set by the environment of the server and not changeable here: ${env.join(', ')}.` : '');
        } catch (e) {
          say('Could not read the settings: ' + ((e && e.message) || e));
        }
        live();
        liveKv();
      }

      async function save(body, message) {
        try {
          const res = await apiFetch('/api/studio/engine', { method: 'POST', body });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { say((data.error && data.error.message) || 'Could not save it.'); return false; }
          saved = data.values || {};
          el('engRestart').style.display = '';
          say(message || 'Saved. The changes take effect when the server restarts.');
          return true;
        } catch (e) {
          say('Could not save it: ' + ((e && e.message) || e));
          return false;
        }
      }

      el('engSave').addEventListener('click', () => save(collect()));
      el('engReset').addEventListener('click', async () => {
        if (!await confirmDialog('Set every option on this page back to its default?')) return;
        const body = {};
        for (const key of Object.keys(FIELDS)) body[key] = typeof defaults[key] === 'boolean' ? defaults[key] : (typeof defaults[key] === 'number' ? defaults[key] : String(defaults[key] ?? ''));
        if (await save(body, 'Back to the defaults. They take effect when the server restarts.')) fill(defaults);
      });
      el('engRestart').addEventListener('click', async () => {
        $('switchTitle').textContent = 'Restarting';
        $('switchText').textContent = 'The server starts again with the new options ...';
        $('switchOverlay').classList.add('open');
        const res = await apiFetch('/api/studio/restart', { method: 'POST' });
        if (!res.ok) { $('switchOverlay').classList.remove('open'); say('The server could not be restarted.'); return; }
        await waitForRestart(() => true, 'Starting the server ...');
      });
      el('engCacheClear').addEventListener('click', async () => {
        const res = await apiFetch('/admin/cache', { method: 'DELETE' });
        const data = await res.json().catch(() => ({}));
        toast(res.ok ? `${data.cleared ?? 0} saved answers removed.` : 'The cache could not be emptied.');
        live();
      });
      el('engKvClear').addEventListener('click', async () => {
        if (!await confirmDialog('Delete every prompt block that is saved on disk?')) return;
        const res = await apiFetch('/admin/kv-tier', { method: 'DELETE' });
        const data = await res.json().catch(() => ({}));
        toast(res.ok ? `${data.removed ?? 0} blocks deleted.` : 'The blocks could not be deleted.');
        liveKv();
      });
      el('engPrefixClear').addEventListener('click', async () => {
        const res = await apiFetch('/admin/prefix-cache', { method: 'DELETE' });
        const data = await res.json().catch(() => ({}));
        toast(res.ok ? `${data.dropped ?? 0} shared prompts forgotten.` : 'The cache could not be emptied.');
      });
      el('engDrain').addEventListener('change', async (e) => {
        const res = await apiFetch('/admin/drain', { method: e.target.checked ? 'POST' : 'DELETE' });
        if (!res.ok) { e.target.checked = !e.target.checked; toast('The server did not accept that.'); }
        else toast(e.target.checked ? 'The server takes no new requests.' : 'The server takes requests again.');
      });

      button.addEventListener('click', load);
    })();
