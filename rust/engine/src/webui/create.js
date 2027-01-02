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
          grid.innerHTML = '<p class="app-item-desc">' + tr("Generated images and videos appear here.") + '</p>';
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
            : `<div style="width:100%;height:140px;border-radius:var(--r-sm);background:var(--surface-2);display:flex;align-items:center;justify-content:center;color:var(--muted-foreground);font-size:12px;" class="mono">${escapeHtml(tr('MJPEG AVI ({0}f)', item.num_frames || ''))}</div>`;
          return `
            <div style="border:1px solid var(--border);border-radius:var(--r-md);padding:10px;display:flex;flex-direction:column;gap:6px;">
              ${thumb}
              <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
                <span class="quant-chip">${isVideo ? escapeHtml(tr('VIDEO')) : escapeHtml(tr('IMAGE'))}</span>
                <span class="mono" style="font-size:11px;color:var(--muted-foreground);">${escapeHtml(item.device || 'cpu')} · ${escapeHtml(String(Math.round(item.elapsed_ms || item.stage_ms?.total_ms || 0)))}ms</span>
              </div>
              <div class="app-item-title" style="font-size:12.5px;line-height:1.35;">${escapeHtml((item.prompt || '').slice(0, 96))}</div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:auto;">
                <a class="btn btn-xs btn-outline" href="/api/studio/media/file/${encodeURIComponent(file)}" download="${file}">${extLabel}</a>
                ${avi}
                <button class="btn btn-xs btn-ghost" data-del-media="${file}" style="color:var(--destructive);margin-left:auto;">${escapeHtml(tr("Delete"))}</button>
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
        toast(tr('Enter a video prompt first.'));
        return;
      }
      const model = $('vidCheckpoint')?.value.trim() || $('vidPresetSel')?.value?.trim() || '';
      if (!model) {
        toast(tr('Choose a Wan checkpoint directory, HF repo id, or single file first.'));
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
      btn.textContent = tr("Generating…");
      if (cancelBtn) cancelBtn.style.display = '';
      if (progWrap) progWrap.style.display = '';
      if (progBar) progBar.style.width = '0%';
      if (progTxt) progTxt.textContent = tr("Starting…");
      out.innerHTML = '<div class="app-item-desc">' + tr("Running pure-Rust Wan video pipeline…") + '</div>';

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
              progTxt.textContent = tr("Denoising step {0}/{1} ({2}%)", st.step, st.total_steps, pct);
            } else if (st.stage) {
              progTxt.textContent = tr('Stage: {0}', st.stage);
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
        const extLabel = isAvi ? tr("Download AVI") : tr("Download APNG");
        const dlLink = url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(url)}" download="${escapeHtml(item.file || (isAvi ? 'video.avi' : 'video.png'))}">${extLabel}</a>` : '';
        const preview = url && !isAvi
          ? `<img src="${escapeHtml(url)}" alt="${escapeHtml(tr('Generated video (APNG)'))}" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">`
          : `<div class="app-item-desc">${tr('MJPEG AVI saved ({0} frames @ {1} fps). Download to play in a media player, or select <b>APNG</b> for inline browser playback.', escapeHtml(String(item.num_frames || num_frames)), escapeHtml(String(item.fps || fps)))}</div>`;
        const reused = item.steps_reused ? tr(' · {0} passes from the step cache', item.steps_reused) : '';
        const fallbacks = Array.isArray(item.cpu_fallbacks) && item.cpu_fallbacks.length
          ? tr(' · cpu_fallbacks=[{0}]', item.cpu_fallbacks.join(', '))
          : '';
        const totalMs = Math.round(item.stage_ms?.total_ms || 0);
        if (progBar) progBar.style.width = '100%';
        if (progTxt) progTxt.textContent = tr('Done in {0}ms', totalMs);
        out.innerHTML = `
          <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
            ${preview}
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="mono" style="font-size:12px;">${escapeHtml(tr('{0} · {1}x{2} · {3}f @ {4}fps · quant={5} · device={6} · seed={7}{8}{9} · {10}ms', item.family || 'wan', String(item.width || ''), String(item.height || ''), String(item.num_frames || ''), String(item.fps || ''), item.weight_quant || '', item.device || 'cpu', String(item.seed ?? ''), reused, fallbacks, totalMs))}</span>
              ${dlLink}
            </div>
          </div>
        `;
        refreshCreateGallery();
      } catch (e) {
        if (progTxt) progTxt.textContent = tr("Stopped / failed");
        out.innerHTML = `<div class="app-item-desc" style="color:var(--destructive);">${escapeHtml(e.message || tr('Video generation failed'))}</div>`;
      } finally {
        stopVideoPoll();
        btn.disabled = false;
        btn.textContent = tr("Generate Video");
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
        toast(tr('Enter a prompt first.'));
        return;
      }
      const ckpt = $('imgCheckpoint').value.trim() || $('imgPresetSel')?.value?.trim() || '';
      if (!ckpt) {
        toast(tr('Choose a diffusers directory or Hugging Face repo id first.'));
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
      btn.textContent = tr("Generating...");
      out.innerHTML = '<div class="app-item-desc">' + tr("Running pure-Rust image pipeline...") + '</div>';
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
        const pngLink = item.url ? `<a class="btn btn-sm btn-outline" href="${escapeHtml(item.url)}" download="${escapeHtml(item.file || 'image.png')}">${escapeHtml(tr("Download PNG"))}</a>` : '';
        const fallbacks = Array.isArray(item.cpu_fallbacks) && item.cpu_fallbacks.length
          ? tr(' · cpu_fallbacks=[{0}]', item.cpu_fallbacks.join(', '))
          : '';
        const reused = item.steps_reused ? tr(' · {0} passes from the step cache', item.steps_reused) : '';
        const filesUsed = Array.isArray(item.files_used) && item.files_used.length
          ? `<div class="mono" style="font-size:11px;color:var(--muted-foreground);">${escapeHtml(tr('files_used: {0}', item.files_used.join(' · ')))}</div>`
          : '';
        out.innerHTML = `
          <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-start;">
            ${imgSrc ? `<img src="${imgSrc}" alt="${escapeHtml(tr('Generated image'))}" style="max-width:100%;border-radius:var(--r-md);border:1px solid var(--border);">` : ''}
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="mono" style="font-size:12px;">${escapeHtml(tr('{0} · quant={1} · device={2} · seed={3}{4}{5} · {6}ms', item.family || '', item.weight_quant || 'f32', item.device || 'cpu', String(item.seed ?? ''), fallbacks, reused, String(item.elapsed_ms || 0)))}</span>
              ${pngLink}
            </div>
            ${filesUsed}
          </div>
        `;
        refreshCreateGallery();
      } catch (e) {
        out.innerHTML = `<div class="app-item-desc" style="color:var(--destructive);">${escapeHtml(e.message || tr('Generation failed'))}</div>`;
      } finally {
        btn.disabled = false;
        btn.textContent = tr("Generate Image");
      }
    }

    function setArenaSideOutput(side, text) {
      const el = $(`arenaOut${side}`);
      if (!el) return;
      if ($('chkArenaMarkdown')?.checked && typeof MD !== 'undefined' && MD && typeof MD.render === 'function') {
        el.innerHTML = MD.render(text || '');
      } else {
        el.textContent = text || '';
      }
    }

    async function runCreateArena() {
      const prompt = $('arenaPromptInput').value.trim();
      if (!prompt) {
        toast(tr('Enter a prompt to compare.'));
        return;
      }
      const btn = $('arenaRunBtn');
      btn.disabled = true;
      const blind = Boolean($('chkArenaBlind')?.checked);
      const modelA = $('arenaModelA').value.trim() || state.status?.model?.name || 'active-model';
      const modelB = $('arenaModelB').value.trim() || state.status?.model?.name || 'active-model';
      const tempA = parseFloat($('arenaTempA').value);
      const tempB = parseFloat($('arenaTempB').value);
      $('arenaMetaA').textContent = blind ? tr('Hidden model A — running...') : tr('Running Side {0} ({1})...', 'A', modelA);
      $('arenaMetaB').textContent = blind ? tr('Hidden model B — running...') : tr('Running Side {0} ({1})...', 'B', modelB);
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
            ? tr('Blind {0} · {1}', side, timingBits.join(' · '))
            : `${v.model} (T=${v.temperature}) · ${timingBits.join(' · ')}`;
          setArenaSideOutput(side, v.msg);
        } else {
          $(`arenaMeta${side}`).textContent = tr("Side {0} error", side);
          $(`arenaOut${side}`).textContent = r.reason?.message || tr('Request failed');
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
        box.innerHTML = `<div class="app-item-desc" style="margin-bottom:4px;">` + tr("Saved datasets:") + `</div>` +
          list.map((d) => `
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:4px 8px;border:1px solid var(--border);border-radius:var(--r-sm);margin-bottom:4px;">
              <span class="mono" style="font-size:12px;">${escapeHtml(d.name)} (${d.examples} rows · ${formatBytes(d.bytes)})</span>
              <span style="display:flex;gap:6px;">
                <a class="btn btn-xs btn-outline" href="/api/studio/tune/datasets/${encodeURIComponent(d.name)}" download="${escapeHtml(d.name)}">${escapeHtml(tr("Download"))}</a>
                <button type="button" class="btn btn-xs btn-ghost" data-del-dataset="${escapeHtml(d.name)}" style="color:var(--destructive);">${escapeHtml(tr("Delete"))}</button>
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
        toast(tr('Add examples (user<TAB>assistant, Q:/A:, or import a document) first.'));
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
        $('recipeMetaText').textContent = tr("Built {0} {1} records", count, format) + (data.saved_path ? tr(" · saved to {0}", data.saved_path) : '');
        $('recipeOutputPre').textContent = jsonl || (data.preview || []).map((x) => JSON.stringify(x)).join('\n');
        if ($('recipeDownloadBtn')) $('recipeDownloadBtn').style.display = jsonl ? '' : 'none';
        refreshDatasets();
      } catch (e) {
        toast(e.message || tr('Recipe build failed'));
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
          if ($('vidStartImgName')) $('vidStartImgName').textContent = tr("Start image: {0}", file.name);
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
        if ($('vidProgressText')) $('vidProgressText').textContent = tr("Cancelling…");
        await apiFetch('/api/studio/media/video/cancel', { method: 'POST' }).catch(() => {});
      });
      $('vidGenerateBtn')?.addEventListener('click', () => runCreateMedia('video'));
      $('arenaRunBtn')?.addEventListener('click', runCreateArena);
      $('arenaResetBtn')?.addEventListener('click', () => {
        createState.votes = { A: 0, tie: 0, B: 0 };
        $('arenaScoreLabel').textContent = tr("Votes — A: 0 · Tie: 0 · B: 0");
      });
      document.querySelectorAll('[data-arena-vote]').forEach((b) => {
        b.addEventListener('click', () => {
          const v = b.dataset.arenaVote;
          createState.votes[v] = (createState.votes[v] || 0) + 1;
          $('arenaScoreLabel').textContent = tr("Votes — A: {0} · Tie: {1} · B: {2}", createState.votes.A, createState.votes.tie, createState.votes.B);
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
            toast(tr('Imported {0} ({1} chars)', file.name, uiFormatNumber(text.length)));
          }
        } catch (err) {
          toast(err.message || tr('Could not extract document'));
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

    // ==========================================================================
    // Data Recipes (blocks): check, test run (samples per block), full run as a job
    // (progress, cancel, resume), dataset view (paging, search, stats, edit/delete rows),
    // and upload to the Hub only on the explicit button. The old converter above stays.
    // ==========================================================================
    const recipeState = {
      dataset: null,
      page: 1,
      perPage: 25,
      query: '',
      jobId: null,
      jobTimer: null,
      maxTokens: 2048,
    };

    function recipeJson() {
      const el = $('recipeJsonInput');
      if (!el) return null;
      try {
        return JSON.parse(el.value);
      } catch {
        return null;
      }
    }

    async function recipeCheck() {
      const box = $('recipeChainBox');
      const meta = $('recipeCheckMeta');
      const recipe = recipeJson();
      if (!recipe) {
        if (meta) meta.textContent = tr("The recipe is not valid JSON.");
        return;
      }
      let data = {};
      try {
        const res = await apiFetch('/api/studio/recipes/check', { method: 'POST', body: { recipe } });
        data = await res.json().catch(() => ({}));
      } catch (e) {
        data = { ok: false, issues: [{ message: String(e && e.message || e) }] };
      }
      if (meta) {
        const issues = data.issues || [];
        meta.textContent = issues.length
          ? issues.map((i) => (i.block ? `${i.block}: ` : '') + i.message).join('\n')
          : tr("Recipe checks out. It will use: {0}", (data.external || []).join(', ') || tr("no web addresses, providers or extra files"));
      }
      if (box) {
        // Render the chain from the recipe itself as well as from the answer, so it shows even
        // when the server is unreachable (the meta line above already reports that case).
        const chainBlocks = (data.blocks && data.blocks.length ? data.blocks : (recipe.blocks || []).map((b, i) => ({ id: b.id || `block${i + 1}`, kind: b.kind || '', label: b.label || b.id || `block${i + 1}` })));
        box.innerHTML = chainBlocks.map((b, i) => `
          <div style="display:flex;align-items:center;gap:8px;padding:6px 8px;border:1px solid var(--border);border-radius:var(--r-sm);margin-bottom:4px;">
            <span aria-hidden="true">${i + 1}</span>
            <strong>${escapeHtml(b.label || b.id)}</strong>
            <span class="mono" style="font-size:12px;color:var(--muted-foreground);">${escapeHtml(b.kind)}</span>
            <span class="recipe-sample mono" data-recipe-block="${escapeHtml(b.id)}" style="font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
          </div>`).join('');
      }
      return data;
    }

    async function recipeTestRun() {
      const recipe = recipeJson();
      if (!recipe) { toast(tr("The recipe is not valid JSON.")); return; }
      const meta = $('recipeCheckMeta');
      if (meta) meta.textContent = tr("Running a test with a few rows…");
      const res = await apiFetch('/api/studio/recipes/test', { method: 'POST', body: { recipe } });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || data.ok === false) {
        if (meta) meta.textContent = (data.issues || []).map((i) => (i.block ? `${i.block}: ` : '') + i.message).join('\n') || data.error?.message || `HTTP ${res.status}`;
        return;
      }
      if (meta) meta.textContent = tr("Test run: {0} rows, {1} problems", data.rows ?? 0, data.problems ?? 0);
      const out = $('recipeOutputPre');
      if (out) out.textContent = (data.preview || []).map((r) => JSON.stringify(r)).join('\n');
      (data.samples || []).forEach((s) => {
        const el = document.querySelector(`[data-recipe-block="${CSS.escape(s.block)}"]`);
        if (el && s.rows && s.rows.length) el.textContent = JSON.stringify(s.rows[0]).slice(0, 160);
      });
      const problems = (data.problem_rows || []).map((r) => r._error || '').filter(Boolean);
      if (problems.length && meta) meta.textContent += '\n' + problems.slice(0, 3).join('\n');
    }

    async function recipePollJob() {
      if (!recipeState.jobId) return;
      const res = await apiFetch(`/api/studio/recipes/jobs/${encodeURIComponent(recipeState.jobId)}`);
      const data = await res.json().catch(() => ({}));
      const meta = $('recipeJobMeta');
      if (meta) {
        const p = data.progress || {};
        meta.textContent = data.status === 'running'
          ? tr("Running: {0} ({1}) — {2} kept, {3} problems", p.block || '', p.kind || '', p.kept ?? 0, p.problems ?? 0)
          : `${data.status}${data.error ? ': ' + data.error : ''}`;
      }
      if (data.status === 'running' || data.status === 'queued') {
        recipeState.jobTimer = setTimeout(recipePollJob, 1200);
      } else {
        recipeState.jobTimer = null;
        if (data.status === 'done') {
          recipeState.dataset = data.output;
          recipeLoadRows();
          refreshDatasets();
        }
      }
    }

    async function recipeStartRun() {
      const recipe = recipeJson();
      if (!recipe) { toast(tr("The recipe is not valid JSON.")); return; }
      const checked = await recipeCheck();
      if (checked && checked.ok === false) return;
      const output = ($('recipeSavePath')?.value || '').trim() || 'recipe-output.jsonl';
      const res = await apiFetch('/api/studio/recipes/run', { method: 'POST', body: { recipe, output } });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { toast(data.error?.message || `HTTP ${res.status}`); return; }
      recipeState.jobId = data.id;
      recipePollJob();
    }

    async function recipeCancelJob() {
      if (!recipeState.jobId) return;
      await apiFetch(`/api/studio/recipes/jobs/${encodeURIComponent(recipeState.jobId)}/cancel`, { method: 'POST', body: {} }).catch(() => {});
      if (recipeState.jobTimer) clearTimeout(recipeState.jobTimer);
      recipePollJob();
    }

    async function recipeResumeJob() {
      if (!recipeState.jobId) {
        const res = await apiFetch('/api/studio/recipes/jobs');
        const data = await res.json().catch(() => ({}));
        const last = (data.jobs || []).find((j) => j.status === 'cancelled' || j.status === 'failed' || j.status === 'running');
        if (!last) { toast(tr("No cancelled run to resume.")); return; }
        recipeState.jobId = last.id;
      }
      const res = await apiFetch(`/api/studio/recipes/jobs/${encodeURIComponent(recipeState.jobId)}/resume`, { method: 'POST', body: {} });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { toast(data.error?.message || `HTTP ${res.status}`); return; }
      recipePollJob();
    }

    async function recipeLoadRows() {
      const name = recipeState.dataset;
      const box = $('recipeRowsBox');
      if (!name || !box) return;
      const qs = new URLSearchParams({ page: String(recipeState.page), per_page: String(recipeState.perPage), q: recipeState.query });
      const res = await apiFetch(`/api/studio/recipes/datasets/${encodeURIComponent(name)}/rows?${qs}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { box.textContent = data.error?.message || `HTTP ${res.status}`; return; }
      const meta = $('recipeRowsMeta');
      if (meta) meta.textContent = tr("Page {0} of {1} · {2} rows match", data.page, data.pages || 1, data.matched ?? 0);
      box.innerHTML = (data.rows || []).map((r) => `
        <div style="display:flex;gap:8px;align-items:flex-start;padding:6px 8px;border:1px solid var(--border);border-radius:var(--r-sm);margin-bottom:4px;">
          <span class="mono" style="font-size:12px;color:var(--muted-foreground);">${r.line}</span>
          <pre class="mono" style="flex:1;white-space:pre-wrap;font-size:12px;margin:0;">${escapeHtml(JSON.stringify(r.row))}</pre>
          <button type="button" class="btn btn-xs btn-outline" data-recipe-edit="${r.line}" aria-label="${escapeHtml(tr("Edit row {0}", r.line))}">${escapeHtml(tr("Edit"))}</button>
          <button type="button" class="btn btn-xs btn-ghost" data-recipe-delrow="${r.line}" style="color:var(--destructive);" aria-label="${escapeHtml(tr("Delete row {0}", r.line))}">${escapeHtml(tr("Delete"))}</button>
        </div>`).join('') || `<div class="app-item-desc">${escapeHtml(tr("No rows on this page."))}</div>`;
    }

    async function recipeStats() {
      const name = recipeState.dataset || ($('recipeSavePath')?.value || '').trim();
      const meta = $('recipeRowsMeta');
      if (!name) { toast(tr("Build or pick a dataset first.")); return; }
      recipeState.dataset = name.replace(/\.jsonl$/i, '');
      const res = await apiFetch(`/api/studio/recipes/datasets/${encodeURIComponent(recipeState.dataset)}/stats?max_tokens=${encodeURIComponent(recipeState.maxTokens)}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { toast(data.error?.message || `HTTP ${res.status}`); return; }
      const tokens = data.tokens_known_rows > 0
        ? tr("{0} tokens in total, {1} per row on average; {2} rows ({3}) are over {4} tokens", data.total_tokens, Math.round(data.mean_tokens || 0), data.rows_over_max_tokens, `${Math.round((data.share_over_max_tokens || 0) * 100)}%`, data.max_tokens)
        : tr("No model is loaded, so token counts use characters: {0} characters in {1} rows", data.characters, data.rows);
      if (meta) meta.textContent = trPlural('recipe.rows.line', data.rows, data.bad_lines ? tr(', {0} bad', data.bad_lines) : '') + ` · ${tokens}`;
      recipeLoadRows();
    }

    async function recipeUpload() {
      const name = recipeState.dataset || ($('recipeSavePath')?.value || '').trim();
      const dataset = ($('recipeHubDataset')?.value || '').trim();
      if (!name) { toast(tr("Build or pick a dataset first.")); return; }
      if (!dataset) { toast(tr("Name the Hub dataset (owner/name) first.")); return; }
      const clean = name.replace(/\.jsonl$/i, '');
      const res = await apiFetch(`/api/studio/recipes/datasets/${encodeURIComponent(clean)}/upload`, { method: 'POST', body: { dataset } });
      const data = await res.json().catch(() => ({}));
      toast(res.ok ? tr("Uploaded to {0}", dataset) : (data.error?.message || `HTTP ${res.status}`));
    }

    function initRecipeBlockListeners() {
      $('recipeCheckBtn')?.addEventListener('click', recipeCheck);
      $('recipeTestBtn')?.addEventListener('click', recipeTestRun);
      $('recipeRunBtn')?.addEventListener('click', recipeStartRun);
      $('recipeCancelBtn')?.addEventListener('click', recipeCancelJob);
      $('recipeResumeBtn')?.addEventListener('click', recipeResumeJob);
      $('recipeStatsBtn')?.addEventListener('click', recipeStats);
      $('recipeUploadBtn')?.addEventListener('click', recipeUpload);
      $('recipePresetSel')?.addEventListener('change', async (e) => {
        const res = await apiFetch('/api/studio/recipes/presets');
        const data = await res.json().catch(() => ({}));
        const preset = (data.recipes || []).find((r) => r.name === e.target.value);
        if (preset && $('recipeJsonInput')) $('recipeJsonInput').value = JSON.stringify(preset, null, 2);
      });
      $('recipeDatasetName')?.addEventListener('change', (e) => {
        recipeState.dataset = e.target.value.replace(/\.jsonl$/i, '');
        recipeState.page = 1;
        recipeLoadRows();
      });
      $('recipeSearchInput')?.addEventListener('input', (e) => {
        recipeState.query = e.target.value;
        recipeState.page = 1;
        recipeLoadRows();
      });
      $('recipePrevBtn')?.addEventListener('click', () => { recipeState.page = Math.max(1, recipeState.page - 1); recipeLoadRows(); });
      $('recipeNextBtn')?.addEventListener('click', () => { recipeState.page += 1; recipeLoadRows(); });
      $('recipeRowsBox')?.addEventListener('click', async (e) => {
        const name = recipeState.dataset;
        if (!name) return;
        const delBtn = e.target.closest('[data-recipe-delrow]');
        if (delBtn) {
          await apiFetch(`/api/studio/recipes/datasets/${encodeURIComponent(name)}/rows/${delBtn.dataset.recipeDelrow}`, { method: 'DELETE' });
          recipeLoadRows();
          return;
        }
        const editBtn = e.target.closest('[data-recipe-edit]');
        if (editBtn) {
          const line = editBtn.dataset.recipeEdit;
          const pre = editBtn.parentElement?.querySelector('pre');
          const current = pre?.textContent || '';
          let parsed = null;
          try { parsed = JSON.parse(current); } catch { parsed = { text: current }; }
          const next = prompt(tr("Edit row {0} as JSON", line), JSON.stringify(parsed));
          if (next == null) return;
          let row = null;
          try { row = JSON.parse(next); } catch { toast(tr("The row is not valid JSON.")); return; }
          await apiFetch(`/api/studio/recipes/datasets/${encodeURIComponent(name)}/rows/${line}`, { method: 'PUT', body: { row } });
          recipeLoadRows();
        }
      });
    }
    initRecipeBlockListeners();
