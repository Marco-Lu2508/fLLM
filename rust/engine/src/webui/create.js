    // ==========================================================================
    // Create Studio: Pure-Rust Image & Video Generation, Model Arena, Data Recipes
    // ==========================================================================
    const createState = {
      tab: 'image',
      votes: { A: 0, tie: 0, B: 0 },
      lastRecipeJsonl: '',
      lastRecipeFile: 'recipe.jsonl',
    };

    function switchCreateTab(tab) {
      createState.tab = tab;
      document.querySelectorAll('#createTabSeg [data-create-tab]').forEach((b) => {
        b.classList.toggle('active', b.dataset.createTab === tab);
      });
      ['image', 'video', 'arena', 'recipes'].forEach((k) => {
        const el = $(`createPane-${k}`);
        if (el) el.style.display = k === tab ? 'flex' : 'none';
      });
      if (tab === 'recipes') refreshDatasets();
      if (tab === 'arena') populateArenaModels();
      refreshCreateGallery();
    }

    function populateArenaModels() {
      const list = $('arenaModelsList');
      if (!list) return;
      const hub = state.modelsHub || {};
      const opts = [];
      const active = state.status?.model?.name;
      if (active) opts.push(active);
      for (const m of [...(hub.cached || []), ...(hub.local || []), ...(hub.found || [])]) {
        const name = m.name || m.path;
        if (name && !opts.includes(name)) opts.push(name);
      }
      if (typeof window.fllmRemoteModels === 'function') {
        for (const rm of window.fllmRemoteModels()) {
          if (rm.id && !opts.includes(rm.id)) opts.push(rm.id);
        }
      }
      list.innerHTML = opts.map((m) => `<option value="${escapeHtml(m)}"></option>`).join('');
    }

    async function refreshCreateGallery() {
      const grid = $('createGalleryGrid');
      if (!grid) return;
      try {
        const res = await apiFetch('/api/studio/media');
        if (!res.ok) return;
        const data = await res.json();
        const presets = data.presets || [];
        const imgSel = $('imgPresetSel');
        const vidSel = $('vidPresetSel');
        if (imgSel && presets.length) {
          const cur = imgSel.value;
          const imgPresets = presets.filter((p) => p.kind === 'image');
          if (imgPresets.length) {
            imgSel.innerHTML = imgPresets.map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`).join('');
            if (cur) imgSel.value = cur;
          }
        }
        if (vidSel && presets.length) {
          const cur = vidSel.value;
          const vidPresets = presets.filter((p) => p.kind === 'video');
          if (vidPresets.length) {
            vidSel.innerHTML = vidPresets.map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`).join('');
            if (cur) vidSel.value = cur;
          }
        }
        const items = data.items || [];
        if (!items.length) {
          grid.innerHTML = '<p class="app-item-desc">Generated images and videos appear here.</p>';
          return;
        }
        grid.innerHTML = items.map((item) => {
          const isVideo = item.kind === 'video';
          const file = escapeHtml(item.gif_file || item.file || '');
          const avi = item.avi_file ? `<a class="btn btn-xs btn-ghost" href="/api/studio/media/file/${encodeURIComponent(item.avi_file)}" download="${escapeHtml(item.avi_file)}">AVI</a>` : '';
          const thumb = file
            ? `<img src="/api/studio/media/file/${encodeURIComponent(file)}" alt="${escapeHtml(item.prompt || file)}" style="width:100%;height:140px;object-fit:cover;border-radius:var(--r-sm);background:var(--surface-2);">`
            : '';
          return `
            <div style="border:1px solid var(--border);border-radius:var(--r-md);padding:10px;display:flex;flex-direction:column;gap:6px;">
              ${thumb}
              <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
                <span class="quant-chip">${isVideo ? 'VIDEO' : 'IMAGE'}</span>
                <span class="mono" style="font-size:11px;color:var(--muted-foreground);">${escapeHtml(item.device || 'cpu')} · ${escapeHtml(String(item.elapsed_ms || 0))}ms</span>
              </div>
              <div class="app-item-title" style="font-size:12.5px;line-height:1.35;">${escapeHtml((item.prompt || '').slice(0, 96))}</div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;">
                <a class="btn btn-xs btn-outline" href="/api/studio/media/file/${encodeURIComponent(file)}" download="${file}">${isVideo ? 'GIF' : 'PNG'}</a>
                ${avi}
                <button class="btn btn-xs btn-ghost" data-del-media="${file}" style="color:var(--destructive);margin-left:auto;">Delete</button>
              </div>
            </div>
          `;
        }).join('');
      } catch {}
    }

    async function runCreateMedia(kind) {
      const isVideo = kind === 'video';
      const prefix = isVideo ? 'vid' : 'img';
      const prompt = $(`${prefix}Prompt`).value.trim();
      if (!prompt) {
        toast('Enter a prompt first.');
        return;
      }
      const btn = $(`${prefix}GenerateBtn`);
      const out = $(`${prefix}OutputBox`);
      const ckpt = $(`${prefix}Checkpoint`).value.trim();
      const seedRaw = $(`${prefix}Seed`).value.trim();
      const seedVal = seedRaw === '' ? 42 : parseInt(seedRaw, 10);
      btn.disabled = true;
      btn.textContent = isVideo ? 'Rendering frames...' : 'Generating...';
      out.innerHTML = `<div class="app-item-desc">Running pure-Rust ${isVideo ? '3D RoPE video' : 'DiT image'} pipeline...</div>`;
      try {
        const body = {
          prompt,
          negative_prompt: $(`${prefix}NegPrompt`).value.trim() || undefined,
          size: $(`${prefix}Size`).value,
          steps: parseInt($(`${prefix}Steps`).value, 10) || 12,
          cfg_scale: parseFloat($(`${prefix}Cfg`).value) || 5.0,
          seed: Number.isNaN(seedVal) ? 42 : seedVal,
          response_format: 'b64_json',
        };
        if (ckpt) body.model = ckpt;
        if (isVideo) {
          body.frames = parseInt($('vidFrames').value, 10) || 12;
          body.fps = parseInt($('vidFps').value, 10) || 8;
        }
        const endpoint = isVideo ? '/v1/videos/generations' : '/v1/images/generations';
        const res = await apiFetch(endpoint, { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        const item = (data.data || [])[0] || {};
        if (isVideo) {
          const gifSrc = item.b64_gif ? `data:image/gif;base64,${item.b64_gif}` : (item.url || '');
          const aviLink = item.avi_url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(item.avi_url)}" download="${escapeHtml(item.avi_file || 'video.avi')}">Download AVI (${item.frames || 0} frames)</a>` : '';
          out.innerHTML = `
            <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
              ${gifSrc ? `<img src="${gifSrc}" alt="Generated video" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">` : ''}
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="mono" style="font-size:12px;">device=${escapeHtml(item.device || 'cpu')} · ${escapeHtml(String(item.elapsed_ms || 0))}ms · ${escapeHtml(String(item.frames || 0))}f @ ${escapeHtml(String(item.fps || 8))}fps</span>
                ${aviLink}
              </div>
            </div>
          `;
        } else {
          const imgSrc = item.b64_json ? `data:image/png;base64,${item.b64_json}` : (item.url || '');
          const pngLink = item.url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(item.url)}" download="${escapeHtml(item.file || 'image.png')}">Download PNG</a>` : '';
          out.innerHTML = `
            <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
              ${imgSrc ? `<img src="${imgSrc}" alt="Generated image" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">` : ''}
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="mono" style="font-size:12px;">device=${escapeHtml(item.device || 'cpu')} · ${escapeHtml(String(item.elapsed_ms || 0))}ms</span>
                ${pngLink}
              </div>
            </div>
          `;
        }
        refreshCreateGallery();
      } catch (e) {
        out.innerHTML = `<div class="app-item-desc" style="color:var(--destructive);">${escapeHtml(e.message || 'Generation failed')}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = isVideo ? 'Generate Video' : 'Generate Image';
      }
    }

    function setArenaSideOutput(side, text) {
      const el = $(`arenaOut${side}`);
      if (!el) return;
      if ($('chkArenaMarkdown')?.checked && typeof renderMarkdown === 'function') {
        el.innerHTML = renderMarkdown(text || '');
      } else {
        el.textContent = text || '';
      }
    }

    async function runCreateArena() {
      const prompt = $('arenaPromptInput').value.trim();
      if (!prompt) {
        toast('Enter a prompt to compare.');
        return;
      }
      const btn = $('arenaRunBtn');
      btn.disabled = true;
      const blind = Boolean($('chkArenaBlind')?.checked);
      const modelA = $('arenaModelA').value.trim() || state.status?.model?.name || 'active-model';
      const modelB = $('arenaModelB').value.trim() || state.status?.model?.name || 'active-model';
      const tempA = parseFloat($('arenaTempA').value);
      const tempB = parseFloat($('arenaTempB').value);
      $('arenaMetaA').textContent = blind ? 'Hidden model A — running...' : `Running Side A (${modelA})...`;
      $('arenaMetaB').textContent = blind ? 'Hidden model B — running...' : `Running Side B (${modelB})...`;
      $('arenaOutA').textContent = '';
      $('arenaOutB').textContent = '';

      const runSide = async (model, temperature) => {
        const t0 = performance.now();
        const ep = typeof window.fllmChatEndpoint === 'function'
          ? window.fllmChatEndpoint(model)
          : { url: '/v1/chat/completions', transform: (b) => b };
        const reqBody = {
          model,
          messages: [{ role: 'user', content: prompt }],
          temperature: Number.isNaN(temperature) ? 0.7 : temperature,
          max_tokens: 512,
          stream: false,
        };
        const res = await apiFetch(ep.url, { method: 'POST', body: ep.transform(reqBody) });
        const dt = Math.max(1, performance.now() - t0);
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        const msg = data.choices?.[0]?.message?.content || '';
        const tok = data.usage?.completion_tokens || Math.max(1, Math.round(msg.length / 4));
        const tgTps = Number(data.timings?.predicted_per_second) || (tok / (dt / 1000));
        const ppTps = Number(data.timings?.prompt_per_second) || 0;
        const ttft = Number(data.timings?.prompt_ms) || 0;
        return { msg, tok, tgTps, ppTps, ttft, dt: Math.round(dt), model, temperature: reqBody.temperature };
      };

      const [resA, resB] = await Promise.allSettled([runSide(modelA, tempA), runSide(modelB, tempB)]);
      for (const [side, r] of [['A', resA], ['B', resB]]) {
        if (r.status === 'fulfilled') {
          const v = r.value;
          const timingBits = [`${v.tok} tok`, `${v.tgTps.toFixed(1)} tok/s`];
          if (v.ppTps > 0) timingBits.push(`PP ${v.ppTps.toFixed(0)} tok/s`);
          if (v.ttft > 0) timingBits.push(`TTFT ${Math.round(v.ttft)}ms`);
          else timingBits.push(`${v.dt}ms`);
          $(`arenaMeta${side}`).textContent = blind
            ? `Blind ${side} · ${timingBits.join(' · ')}`
            : `${v.model} (T=${v.temperature}) · ${timingBits.join(' · ')}`;
          setArenaSideOutput(side, v.msg);
        } else {
          $(`arenaMeta${side}`).textContent = `Side ${side} error`;
          $(`arenaOut${side}`).textContent = r.reason?.message || 'Request failed';
        }
      }
      btn.disabled = false;
    }

    async function refreshDatasets() {
      const box = $('recipeDatasetsBox');
      if (!box) return;
      try {
        const res = await apiFetch('/api/studio/tune/datasets');
        if (!res.ok) return;
        const data = await res.json();
        const list = data.datasets || [];
        if (!list.length) { box.innerHTML = ''; return; }
        box.innerHTML = `<div class="app-item-desc" style="margin-bottom:4px;">Saved datasets:</div>` +
          list.map((d) => `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:4px 8px;border:1px solid var(--border);border-radius:var(--r-sm);margin-bottom:4px;">
              <span class="mono" style="font-size:12px;">${escapeHtml(d.name)} (${d.examples} rows · ${formatBytes(d.bytes)})</span>
              <span style="display:flex;gap:6px;">
                <a class="btn btn-xs btn-outline" href="/api/studio/tune/datasets/${encodeURIComponent(d.name)}" download="${escapeHtml(d.name)}">Download</a>
                <button type="button" class="btn btn-xs btn-ghost" data-del-dataset="${escapeHtml(d.name)}" style="color:var(--destructive);">Delete</button>
              </span>
            </div>`).join('');
      } catch {}
    }

    async function buildCreateRecipe() {
      const raw = $('recipeRawText').value;
      const format = $('recipeFormatSel').value;
      const system = $('recipeSystemPrompt')?.value.trim() || 'You are a helpful assistant.';
      const save_as = $('recipeSavePath').value.trim() || undefined;
      if (!raw.trim()) {
        toast('Add examples (user<TAB>assistant, Q:/A:, or import a document) first.');
        return;
      }
      const examples = raw
        .split('\n')
        .map((line) => line.trim())
        .filter((line) => line.includes('\t'))
        .map((line) => {
          const idx = line.indexOf('\t');
          return { user: line.slice(0, idx).trim(), assistant: line.slice(idx + 1).trim() };
        })
        .filter((p) => p.user && p.assistant);
      const body = examples.length ? { format, system, save_as, examples } : { format, system, save_as, text: raw };
      try {
        const res = await apiFetch('/api/studio/tune/recipe', { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        const count = data.examples ?? data.count ?? 0;
        const jsonl = data.jsonl || '';
        createState.lastRecipeJsonl = jsonl;
        createState.lastRecipeFile = (save_as || `dataset-${format}.jsonl`).replace(/\.jsonl$/i, '') + '.jsonl';
        $('recipeMetaText').textContent = `Built ${count} ${format} records${data.saved_path ? ` · saved to ${data.saved_path}` : ''}`;
        $('recipeOutputPre').textContent = jsonl || (data.preview || []).map((x) => JSON.stringify(x)).join('\n');
        if ($('recipeDownloadBtn')) $('recipeDownloadBtn').style.display = jsonl ? '' : 'none';
        refreshDatasets();
      } catch (e) {
        toast(e.message || 'Recipe build failed');
      }
    }

    function initCreateListeners() {
      $('createTabSeg')?.addEventListener('click', (e) => {
        const b = e.target.closest('[data-create-tab]');
        if (b) switchCreateTab(b.dataset.createTab);
      });
      $('imgPresetSel')?.addEventListener('change', (e) => {
        if (e.target.value && !e.target.value.startsWith('builtin-')) $('imgCheckpoint').placeholder = e.target.value;
      });
      $('vidPresetSel')?.addEventListener('change', (e) => {
        if (e.target.value && !e.target.value.startsWith('builtin-')) $('vidCheckpoint').placeholder = e.target.value;
      });
      $('btnBrowseImgCkpt')?.addEventListener('click', async () => {
        const r = await apiFetch('/api/studio/pick-file', { method: 'POST', body: { kind: 'model' } });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.path) $('imgCheckpoint').value = d.path;
      });
      $('btnBrowseVidCkpt')?.addEventListener('click', async () => {
        const r = await apiFetch('/api/studio/pick-file', { method: 'POST', body: { kind: 'model' } });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.path) $('vidCheckpoint').value = d.path;
      });
      $('imgGenerateBtn')?.addEventListener('click', () => runCreateMedia('image'));
      $('vidGenerateBtn')?.addEventListener('click', () => runCreateMedia('video'));
      $('arenaRunBtn')?.addEventListener('click', runCreateArena);
      $('arenaResetBtn')?.addEventListener('click', () => {
        createState.votes = { A: 0, tie: 0, B: 0 };
        $('arenaScoreLabel').textContent = 'Votes — A: 0 · Tie: 0 · B: 0';
      });
      document.querySelectorAll('[data-arena-vote]').forEach((b) => {
        b.addEventListener('click', () => {
          const v = b.dataset.arenaVote;
          createState.votes[v] = (createState.votes[v] || 0) + 1;
          $('arenaScoreLabel').textContent = `Votes — A: ${createState.votes.A} · Tie: ${createState.votes.tie} · B: ${createState.votes.B}`;
        });
      });
      $('btnRecipeImport')?.addEventListener('click', () => $('recipeImportInput')?.click());
      $('recipeImportInput')?.addEventListener('change', async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        try {
          const buf = await file.arrayBuffer();
          const res = await fetch(`/api/studio/extract?name=${encodeURIComponent(file.name)}`, {
            method: 'POST',
            headers: state.apiKey ? { Authorization: `Bearer ${state.apiKey}` } : {},
            body: buf,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
          const text = (data.text || '').trim();
          if (text) {
            $('recipeRawText').value = $('recipeRawText').value.trim() ? `${$('recipeRawText').value.trim()}\n\n${text}` : text;
            toast(`Imported ${file.name} (${text.length.toLocaleString()} chars)`);
          }
        } catch (err) {
          toast(err.message || 'Could not extract document');
        } finally {
          e.target.value = '';
        }
      });
      $('recipeBuildBtn')?.addEventListener('click', buildCreateRecipe);
      $('recipeDownloadBtn')?.addEventListener('click', () => {
        if (!createState.lastRecipeJsonl) return;
        const blob = new Blob([createState.lastRecipeJsonl], { type: 'application/x-ndjson' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = createState.lastRecipeFile || 'dataset.jsonl';
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      $('recipeDatasetsBox')?.addEventListener('click', async (e) => {
        const del = e.target.closest('[data-del-dataset]');
        if (!del) return;
        await apiFetch(`/api/studio/tune/datasets/${encodeURIComponent(del.dataset.delDataset)}`, { method: 'DELETE' });
        refreshDatasets();
      });
      $('createGalleryGrid')?.addEventListener('click', async (e) => {
        const btn = e.target.closest('[data-del-media]');
        if (!btn) return;
        await apiFetch(`/api/studio/media/file/${encodeURIComponent(btn.dataset.delMedia)}`, { method: 'DELETE' });
        refreshCreateGallery();
      });
    }
    initCreateListeners();
