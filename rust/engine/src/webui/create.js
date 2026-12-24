    // ==========================================================================
    // Create Studio: Pure-Rust Image & Video Generation, Model Arena, Data Recipes
    // ==========================================================================
    const createState = {
      tab: 'image',
      votes: { A: 0, tie: 0, B: 0 },
      lastRecipeJsonl: '',
      lastRecipeFile: 'recipe.jsonl',
      videoStartImage: null,
      videoPollTimer: null,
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
          const file = escapeHtml(item.file || item.gif_file || '');
          const isAvi = file.toLowerCase().endsWith('.avi');
          const extLabel = isVideo ? (isAvi ? 'AVI' : 'APNG') : 'PNG';
          const avi = item.avi_file ? `<a class="btn btn-xs btn-ghost" href="/api/studio/media/file/${encodeURIComponent(item.avi_file)}" download="${escapeHtml(item.avi_file)}">AVI</a>` : '';
          const thumb = file && !isAvi
            ? `<img src="/api/studio/media/file/${encodeURIComponent(file)}" alt="${escapeHtml(item.prompt || file)}" style="width:100%;height:140px;object-fit:cover;border-radius:var(--r-sm);background:var(--surface-2);">`
            : `<div style="width:100%;height:140px;border-radius:var(--r-sm);background:var(--surface-2);display:flex;align-items:center;justify-content:center;color:var(--muted-foreground);font-size:12px;" class="mono">MJPEG AVI (${escapeHtml(String(item.num_frames || ''))}f)</div>`;
          return `
            <div style="border:1px solid var(--border);border-radius:var(--r-md);padding:10px;display:flex;flex-direction:column;gap:6px;">
              ${thumb}
              <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
                <span class="quant-chip">${isVideo ? 'VIDEO' : 'IMAGE'}</span>
                <span class="mono" style="font-size:11px;color:var(--muted-foreground);">${escapeHtml(item.device || 'cpu')} · ${escapeHtml(String(Math.round(item.elapsed_ms || item.stage_ms?.total_ms || 0)))}ms</span>
              </div>
              <div class="app-item-title" style="font-size:12.5px;line-height:1.35;">${escapeHtml((item.prompt || '').slice(0, 96))}</div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;">
                <a class="btn btn-xs btn-outline" href="/api/studio/media/file/${encodeURIComponent(file)}" download="${file}">${extLabel}</a>
                ${avi}
                <button class="btn btn-xs btn-ghost" data-del-media="${file}" style="color:var(--destructive);margin-left:auto;">Delete</button>
              </div>
            </div>
          `;
        }).join('');
      } catch {}
    }

    function stopVideoPoll() {
      if (createState.videoPollTimer) {
        clearInterval(createState.videoPollTimer);
        createState.videoPollTimer = null;
      }
    }

    async function runCreateVideo() {
      const out = $('vidOutputBox');
      const prompt = $('vidPrompt')?.value.trim() || '';
      if (!prompt) {
        toast('Enter a video prompt first.');
        return;
      }
      const model = $('vidCheckpoint')?.value.trim() || $('vidPresetSel')?.value?.trim() || '';
      if (!model) {
        toast('Choose a Wan checkpoint directory, HF repo id, or single file first.');
        return;
      }
      const btn = $('vidGenerateBtn');
      const cancelBtn = $('vidCancelBtn');
      const progWrap = $('vidProgressWrap');
      const progBar = $('vidProgressBar');
      const progTxt = $('vidProgressText');
      const seedRaw = $('vidSeed')?.value.trim() || '';
      const seedVal = seedRaw === '' ? undefined : parseInt(seedRaw, 10);
      const cfgRaw = parseFloat($('vidCfg')?.value);
      const stepCacheRaw = parseFloat($('vidStepCache')?.value);
      const quant = $('vidQuant')?.value || undefined;
      const response_format = $('vidFormat')?.value || 'apng';
      const num_frames = parseInt($('vidFrames')?.value, 10) || 17;
      const fps = parseInt($('vidFps')?.value, 10) || 16;
      const steps = parseInt($('vidSteps')?.value, 10) || 20;

      btn.disabled = true;
      btn.textContent = 'Generating…';
      if (cancelBtn) cancelBtn.style.display = '';
      if (progWrap) progWrap.style.display = '';
      if (progBar) progBar.style.width = '0%';
      if (progTxt) progTxt.textContent = 'Starting…';
      out.innerHTML = '<div class="app-item-desc">Running pure-Rust Wan video pipeline…</div>';

      stopVideoPoll();
      createState.videoPollTimer = setInterval(async () => {
        try {
          const sr = await apiFetch('/api/studio/media/video/status');
          if (!sr.ok) return;
          const st = await sr.json();
          if (progTxt) {
            if (st.stage === 'denoise' && st.total_steps > 0) {
              const pct = Math.min(100, Math.round((st.step / st.total_steps) * 100));
              if (progBar) progBar.style.width = `${pct}%`;
              progTxt.textContent = `Denoising step ${st.step}/${st.total_steps} (${pct}%)`;
            } else if (st.stage) {
              progTxt.textContent = `Stage: ${st.stage}`;
            }
          }
        } catch {}
      }, 600);

      try {
        const body = {
          prompt,
          model,
          model_low_noise: $('vidLowNoise')?.value.trim() || undefined,
          negative_prompt: $('vidNegPrompt')?.value.trim() || undefined,
          size: $('vidSize')?.value || '832x480',
          num_frames,
          fps,
          steps,
          guidance: Number.isNaN(cfgRaw) ? 5.0 : cfgRaw,
          seed: seedVal !== undefined && !Number.isNaN(seedVal) ? seedVal : undefined,
          quant,
          step_cache: stepCacheRaw > 0 ? stepCacheRaw : undefined,
          image: createState.videoStartImage || undefined,
          response_format,
        };
        const res = await apiFetch('/v1/videos/generations', { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        const item = (data.data || [])[0] || {};
        const url = item.url || '';
        const isAvi = (item.container || '').includes('avi') || url.toLowerCase().endsWith('.avi');
        const extLabel = isAvi ? 'Download AVI' : 'Download APNG';
        const dlLink = url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(url)}" download="${escapeHtml(item.file || (isAvi ? 'video.avi' : 'video.png'))}">${extLabel}</a>` : '';
        const preview = url && !isAvi
          ? `<img src="${escapeHtml(url)}" alt="Generated video (APNG)" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">`
          : `<div class="app-item-desc">MJPEG AVI saved (${escapeHtml(String(item.num_frames || num_frames))} frames @ ${escapeHtml(String(item.fps || fps))} fps). Download to play in a media player, or select <b>APNG</b> for inline browser playback.</div>`;
        const reused = item.steps_reused ? ` · ${item.steps_reused} passes from step cache` : '';
        const fallbacks = Array.isArray(item.cpu_fallbacks) && item.cpu_fallbacks.length
          ? ` · cpu_fallbacks=[${item.cpu_fallbacks.join(', ')}]`
          : '';
        const totalMs = Math.round(item.stage_ms?.total_ms || 0);
        if (progBar) progBar.style.width = '100%';
        if (progTxt) progTxt.textContent = `Done in ${totalMs}ms`;
        out.innerHTML = `
          <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
            ${preview}
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="mono" style="font-size:12px;">${escapeHtml(item.family || 'wan')} · ${escapeHtml(String(item.width || ''))}x${escapeHtml(String(item.height || ''))} · ${escapeHtml(String(item.num_frames || ''))}f @ ${escapeHtml(String(item.fps || ''))}fps · quant=${escapeHtml(item.weight_quant || '')} · device=${escapeHtml(item.device || 'cpu')} · seed=${escapeHtml(String(item.seed ?? ''))}${escapeHtml(reused)}${escapeHtml(fallbacks)} · ${totalMs}ms</span>
              ${dlLink}
            </div>
          </div>
        `;
        refreshCreateGallery();
      } catch (e) {
        if (progTxt) progTxt.textContent = 'Stopped / failed';
        out.innerHTML = `<div class="app-item-desc" style="color:var(--destructive);">${escapeHtml(e.message || 'Video generation failed')}</div>`;
      } finally {
        stopVideoPoll();
        btn.disabled = false;
        btn.textContent = 'Generate Video';
        if (cancelBtn) cancelBtn.style.display = 'none';
      }
    }

    async function runCreateMedia(kind) {
      if (kind === 'video') {
        return runCreateVideo();
      }
      const out = $('imgOutputBox');
      const prompt = $('imgPrompt').value.trim();
      if (!prompt) {
        toast('Enter a prompt first.');
        return;
      }
      const ckpt = $('imgCheckpoint').value.trim() || $('imgPresetSel')?.value?.trim() || '';
      if (!ckpt) {
        toast('Choose a diffusers directory or Hugging Face repo id first.');
        return;
      }
      const btn = $('imgGenerateBtn');
      const seedRaw = $('imgSeed').value.trim();
      const seedVal = seedRaw === '' ? undefined : parseInt(seedRaw, 10);
      const cfgRaw = parseFloat($('imgCfg').value);
      const stepCache = parseFloat($('imgStepCache')?.value);
      const textEncoder = $('imgTextEncoder')?.value?.trim() || undefined;
      const textEncoder2 = $('imgTextEncoder2')?.value?.trim() || undefined;
      const vae = $('imgVae')?.value?.trim() || undefined;
      const loraPath = $('imgLoraPath')?.value?.trim() || '';
      const loraStrengthRaw = parseFloat($('imgLoraStrength')?.value);
      const loras = loraPath
        ? [{ path: loraPath, strength: Number.isNaN(loraStrengthRaw) ? 1.0 : loraStrengthRaw }]
        : undefined;
      btn.disabled = true;
      btn.textContent = 'Generating...';
      out.innerHTML = '<div class="app-item-desc">Running pure-Rust image pipeline...</div>';
      try {
        const body = {
          prompt,
          model: ckpt,
          negative_prompt: $('imgNegPrompt').value.trim() || undefined,
          size: $('imgSize').value,
          steps: parseInt($('imgSteps').value, 10) || 8,
          cfg_scale: Number.isNaN(cfgRaw) ? 0.0 : cfgRaw,
          step_cache: stepCache > 0 ? stepCache : undefined,
          seed: seedVal !== undefined && !Number.isNaN(seedVal) ? seedVal : undefined,
          text_encoder: textEncoder,
          text_encoder_2: textEncoder2,
          vae,
          loras,
          response_format: 'b64_json',
        };
        const res = await apiFetch('/v1/images/generations', { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
        const item = (data.data || [])[0] || {};
        const imgSrc = item.b64_json ? `data:image/png;base64,${item.b64_json}` : (item.url || '');
        const pngLink = item.url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(item.url)}" download="${escapeHtml(item.file || 'image.png')}">Download PNG</a>` : '';
        const fallbacks = Array.isArray(item.cpu_fallbacks) && item.cpu_fallbacks.length
          ? ` · cpu_fallbacks=[${item.cpu_fallbacks.join(', ')}]`
          : '';
        const reused = item.steps_reused ? ` · ${item.steps_reused} passes from the step cache` : '';
        const filesUsed = Array.isArray(item.files_used) && item.files_used.length
          ? `<div class="mono" style="font-size:11px;color:var(--muted-foreground);">files_used: ${escapeHtml(item.files_used.join(' · '))}</div>`
          : '';
        out.innerHTML = `
          <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
            ${imgSrc ? `<img src="${imgSrc}" alt="Generated image" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">` : ''}
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="mono" style="font-size:12px;">${escapeHtml(item.family || '')} · quant=${escapeHtml(item.weight_quant || 'f32')} · device=${escapeHtml(item.device || 'cpu')} · seed=${escapeHtml(String(item.seed ?? ''))}${escapeHtml(fallbacks)}${escapeHtml(reused)} · ${escapeHtml(String(item.elapsed_ms || 0))}ms</span>
              ${pngLink}
            </div>
            ${filesUsed}
          </div>
        `;
        refreshCreateGallery();
      } catch (e) {
        out.innerHTML = `<div class="app-item-desc" style="color:var(--destructive);">${escapeHtml(e.message || 'Generation failed')}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Generate Image';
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
        if (e.target.value) $('imgCheckpoint').value = e.target.value;
      });
      $('btnBrowseImgCkpt')?.addEventListener('click', async () => {
        const r = await apiFetch('/api/studio/pick-file', { method: 'POST', body: { kind: 'folder' } });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.path) $('imgCheckpoint').value = d.path;
      });
      $('imgGenerateBtn')?.addEventListener('click', () => runCreateMedia('image'));
      $('vidPresetSel')?.addEventListener('change', (e) => {
        if (e.target.value && $('vidCheckpoint')) $('vidCheckpoint').value = e.target.value;
      });
      $('btnBrowseVidCkpt')?.addEventListener('click', async () => {
        const r = await apiFetch('/api/studio/pick-file', { method: 'POST', body: { kind: 'folder' } });
        const d = await r.json().catch(() => ({}));
        if (r.ok && d.path && $('vidCheckpoint')) $('vidCheckpoint').value = d.path;
      });
      $('vidStartImage')?.addEventListener('change', (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          createState.videoStartImage = typeof reader.result === 'string' ? reader.result : null;
          if ($('vidStartImgName')) $('vidStartImgName').textContent = `Start image: ${file.name}`;
          if ($('vidStartImgMeta')) $('vidStartImgMeta').style.display = 'flex';
        };
        reader.readAsDataURL(file);
      });
      $('btnClearVidStartImg')?.addEventListener('click', () => {
        createState.videoStartImage = null;
        if ($('vidStartImage')) $('vidStartImage').value = '';
        if ($('vidStartImgMeta')) $('vidStartImgMeta').style.display = 'none';
      });
      $('vidCancelBtn')?.addEventListener('click', async () => {
        if ($('vidProgressText')) $('vidProgressText').textContent = 'Cancelling…';
        await apiFetch('/api/studio/media/video/cancel', { method: 'POST' }).catch(() => {});
      });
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
