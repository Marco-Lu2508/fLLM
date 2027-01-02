    // ==========================================================================
    // Models: what is loaded, what is on this computer, search and download from Hugging Face,
    // and switching the loaded model (the server restarts itself with the new model).
    // ==========================================================================
    const nf = (n) => uiFormatNumber(Number(n || 0));
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    /** One line about the computer: processor, graphics cards and the memory a model can use. */
    function describeComputer(hw, hub) {
      if (!hw && state.hardwareError) return tr('The hardware could not be read: {0}', state.hardwareError);
      const devices = hw?.devices || [];
      const names = [];
      for (const d of devices.filter((x) => x.backend === 'cpu')) names.unshift(d.name);
      // one entry per physical device: the same chip is listed once per driver interface
      for (const d of mergeDevices(devices.filter((x) => x.backend !== 'cpu' && x.backend !== 'npu' && x.available !== false), '')) {
        const label = `${d.name}${d.dev_type === 'gpu' ? ` (${formatBytes(d.total_memory_bytes)})` : ''}`;
        if (!names.includes(label)) names.push(label);
      }
      const usable = Number(hub?.available_memory_bytes || 0);
      const tail = usable ? tr('{0} usable for a model', formatBytes(usable)) : tr('memory unknown');
      return `${names.join(' · ') || tr('Unknown processor')} · ${tail}`;
    }


    async function refreshHub() {
      try {

        const res = await apiFetch('/api/studio/models');
        if (!res.ok) return;
        state.modelsHub = await res.json();
        renderHub();
        pollDownloads();
        refreshAccount();
        if (!state.updateChecked) { state.updateChecked = true; checkUpdate(); }
        if (!state.hardware) { // looking at the hardware can take a moment: the page is shown first
          try {
            const hw = await apiFetch('/api/studio/hardware');
            if (hw.ok) state.hardware = await hw.json();
            else state.hardwareError = (await hw.json().catch(() => ({}))).error?.message || `HTTP ${hw.status}`;
          } catch (e) { state.hardwareError = e.message; }
          renderHub();
        }
      } catch { /* the server is restarting: the next call asks again */ }
    }

    /** The model menu in the header lists the downloaded models too, each with a button that loads it (the same steps as on the Models page). */
    async function fillModelMenu() {
      if (state.modelsHub) paintModelMenu(); // what was known the last time shows at once, the fresh list replaces it
      try {
        const res = await apiFetch('/api/studio/models');
        if (!res.ok) return;
        state.modelsHub = await res.json();
      } catch { return; }
      paintModelMenu();
    }
    function paintModelMenu() {
      const hub = state.modelsHub || {};
      const current = String(state.status?.model?.name || '').toLowerCase();
      const rows = [
        ...(hub.local || []).map((l) => ({ name: l.name, ref: l.path, key: l.name, size: l.size_bytes })),
        ...(hub.cached || []).map((c) => ({ name: c.name, ref: c.name, key: baseName(c.path), size: c.size_bytes })),
      ].filter((r) => !current || !String(r.name).toLowerCase().includes(current) && !current.includes(String(r.name).toLowerCase().replace(/\.gguf$/, '')));
      $('modelDropdownMoreHead').style.display = rows.length ? '' : 'none';
      $('modelDropdownMore').style.display = rows.length ? '' : 'none';
      $('modelDropdownMore').innerHTML = rows.slice(0, 12).map((r) => `
        <button class="nav-item" data-menu-load="${escapeHtml(r.ref)}" data-label="${escapeHtml(r.name)}" data-key="${escapeHtml(r.key)}" title="${escapeHtml(tr('Restart the server with this model'))}">
          <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;">${escapeHtml(r.name)}</span>
          <span class="quant-chip" style="margin-left:auto;">${formatBytes(r.size)}</span>
        </button>`).join('');
    }
    document.addEventListener('click', (e) => {
      const b = e.target.closest && e.target.closest('[data-menu-load]');
      if (!b) return;
      $('modelDropdownMenu').classList.remove('open');
      loadModel(b.dataset.menuLoad, b.dataset.label, b.dataset.key);
    });

    /** Whether a model of `bytes` is likely to run in the memory that is free right now. */
    function fitBadge(bytes) {
      const free = Number(state.modelsHub?.available_memory_bytes || 0);
      if (!bytes || !free) return '';
      const ok = bytes * 1.15 < free;
      return `<span class="fit ${ok ? 'fit-ok' : 'fit-no'}" title="${escapeHtml(ok ? tr("Should fit into the memory that is free") : tr("May not fit into the memory that is free"))}">${ok ? tr("fits in memory") : tr("may not fit")}</span>`;
    }

    function renderRecommended(hub) {
      const byId = new Map((hub.catalog || []).map((e) => [e.id, e]));
      // the suggestions use the 4-bit quantization: nearly as good as the big ones, much smaller and faster
      const picks = (hub.recommended || []).map((id) => byId.get(id)).filter(Boolean).map((e) => {
        const v = (e.variants || []).find((x) => x.quant === 'Q4_K_M');
        return v ? { ...e, recommended_quant: v.quant, estimated_bytes: v.estimated_bytes } : e;
      });
      $('recommendedCards').innerHTML = picks.length ? `
        <p class="app-item-desc" style="margin-top:12px;">${escapeHtml(tr("Models that run well here:"))}</p>
        ${picks.map((entry) => `
        <div class="catalog-row">
          <div class="catalog-name">
            <strong>${escapeHtml(entry.display_name)}</strong>
            <span class="quant-chip">${escapeHtml(entry.recommended_quant)}</span>${entry.vision ? '<span class="quant-chip">' + tr("vision") + '</span>' : ''}
            ${entry.installed ? '<span class="quant-chip">' + tr("on this computer") + '</span>' : `<small class="mono">${escapeHtml(tr('about {0} GB', (Number(entry.estimated_bytes || 0) / 1073741824).toFixed(1)))}</small>`}
          </div>
          <div class="app-item-actions">
            ${entry.installed
              ? `<button class="btn btn-sm btn-primary" data-load="${escapeHtml(entry.installed.ref)}" data-label="${escapeHtml(entry.display_name)}" data-key="${escapeHtml(baseName(entry.installed.path))}">${escapeHtml(tr("Load"))}</button>`
              : `<button class="btn btn-sm btn-primary" data-download="${escapeHtml(entry.id)}" data-quant="${escapeHtml(entry.recommended_quant)}" data-then-load="1">${escapeHtml(tr("Download and start"))}</button>`}
          </div>
        </div>`).join('')}` : '';
    }

    function renderHub() {
      const hub = state.modelsHub || {};
      $('computerSummary').textContent = tr(describeComputer(state.hardware, hub));
      renderRecommended(hub);
      const m = state.status?.model || hub.loaded || {};
      const lo = m.load_options || {};
      let shownOptions = lo.device ? tr('device: {0} · GPU layers: {1} · threads: {2} · conversation memory: {3} · chats at once: {4}', String(lo.device), String(lo.gpu_layers), String(lo.threads), String(lo.kv_cache_type), String(m.max_sequences || lo.max_seqs)) : '';
      if (shownOptions && lo.speculative && lo.speculative !== 'auto') shownOptions = tr('{0} · speculative decoding: {1}', shownOptions, String(lo.speculative));
      $('loadedModelHubItem').innerHTML = `
        <div class="app-card-item">
          <div class="app-item-info">
            <div class="app-item-title">${escapeHtml(m.name || 'Model')} <span class="quant-chip">${escapeHtml(m.quantization || '')}</span></div>
            <div class="app-item-desc mono">${escapeHtml(tr('{0} · {1} · {2} · {3} tokens of context', m.arch || '', m.parameter_size || '', formatBytes(m.size_bytes), nf(m.max_context)))}</div>
            ${shownOptions ? `<div class="app-item-desc mono">${escapeHtml(shownOptions)}</div>` : ''}
          </div>
          <div class="app-item-actions">
            <button class="btn btn-sm btn-primary" data-use-model="1">` + tr("Chat") + `</button>
            <button class="btn btn-sm btn-outline" data-unload="1" title="${escapeHtml(tr('Stops the model and frees its memory'))}">` + tr("Unload") + `</button>
          </div>
        </div>`;

      const cached = hub.cached || [];
      const local = (hub.local || []).map((l) => `
        <div class="app-card-item">
          <div class="app-item-info">
            <div class="app-item-title mono">${escapeHtml(l.name)} ${fitBadge(l.size_bytes)}</div>
            <div class="app-item-desc mono">${formatBytes(l.size_bytes)} · ${escapeHtml(l.path)}</div>
          </div>
          <div class="app-item-actions">
            <button class="btn btn-sm btn-secondary" data-load="${escapeHtml(l.path)}" data-label="${escapeHtml(l.name)}" data-key="${escapeHtml(l.name)}">${escapeHtml(tr("Load"))}</button>
            <button class="btn btn-sm btn-ghost" data-del-local="${escapeHtml(l.path)}" title="${escapeHtml(tr('Takes it off this list; the file stays on disk'))}"></button>
          </div>
        </div>`).join('');
      const cachedHtml = local + (cached.length ? cached.map((c) => `
        <div class="app-card-item">
          <div class="app-item-info">
            <div class="app-item-title mono">${escapeHtml(c.name)} ${fitBadge(c.size_bytes)}</div>
            <div class="app-item-desc mono">${formatBytes(c.size_bytes)} · ${escapeHtml(c.path)}</div>
          </div>
          <div class="app-item-actions">
            <button class="btn btn-sm btn-secondary" data-load="${escapeHtml(c.name)}" data-key="${escapeHtml(baseName(c.path))}" title="${escapeHtml(tr('Restart the server with this model'))}">${escapeHtml(tr("Load"))}</button>
            <button class="btn btn-sm btn-ghost" data-del-cache="${escapeHtml(c.name)}">${escapeHtml(tr("Delete"))}</button>
          </div>
        </div>`).join('') : '');

      const found = (hub.found || []).map((f) => `
        <div class="app-card-item">
          <div class="app-item-info">
            <div class="app-item-title mono">${escapeHtml(f.name)} ${fitBadge(f.size_bytes)} <span class="quant-chip">${escapeHtml(f.source)}</span></div>
            <div class="app-item-desc mono">${formatBytes(f.size_bytes)} · ${escapeHtml(f.path)}</div>
          </div>
          <div class="app-item-actions">
            <button class="btn btn-sm btn-secondary" data-load="${escapeHtml(f.path)}" data-label="${escapeHtml(f.name)}" data-key="${escapeHtml(f.name)}">${escapeHtml(tr("Load"))}</button>
            <button class="btn btn-sm btn-ghost" data-add-found="${escapeHtml(f.path)}" title="${escapeHtml(tr('Keeps it in this list; the file stays where it is'))}"></button>
          </div>
        </div>`).join('');
      const foundBlock = found ? `<p class="app-item-desc" style="margin-top:12px;">${escapeHtml(tr("Found on this computer (the files stay where they are):"))}</p>${found}` : '';
      $('cachedModelsHubList').innerHTML = (cachedHtml || foundBlock) ? `${cachedHtml}${foundBlock}` : '<p class="app-item-desc">' + tr("No models on this computer yet. Download one below or add a file you already have.") + '</p>';

      const q = ($('hubSearchInput').value || '').toLowerCase().trim();
      const all = (hub.catalog || []).filter((item) => !q || item.id.toLowerCase().includes(q) || item.architecture.toLowerCase().includes(q));
      // what fits first, the biggest of those on top; models that are too large for this computer stay hidden until asked for
      const rank = (e) => (e.fits === false ? 1 : 0);
      all.sort((a, b) => rank(a) - rank(b) || Number(b.parameters_billion) - Number(a.parameters_billion));
      const tooLarge = all.filter((e) => e.fits === false).length;
      const cat = state.showLarge ? all : all.filter((e) => e.fits !== false);
      $('hubCatalogCards').innerHTML = cat.map((entry) => `
        <div class="catalog-row">
          <div class="catalog-name">
            <strong>${escapeHtml(entry.display_name)}</strong>
            <span class="quant-chip">${escapeHtml(entry.architecture)}</span>${entry.vision ? '<span class="quant-chip">' + tr("vision") + '</span>' : ''}
            ${entry.installed ? '<span class="quant-chip">' + tr("on this computer") + '</span>' : `<small class="mono">${escapeHtml(entry.recommended_quant)}, ${escapeHtml(tr('about {0} GB', (Number(entry.estimated_bytes || 0) / 1073741824).toFixed(1)))} ${fitBadge(entry.estimated_bytes)}</small>`}
          </div>
          <div class="app-item-actions">
            <button class="btn btn-sm btn-outline" data-inspect="${escapeHtml(entry.default_repo || entry.gguf_repo || '')}">${escapeHtml(tr("Files"))}</button>
            ${entry.installed
              ? `<button class="btn btn-sm btn-secondary" data-load="${escapeHtml(entry.installed.ref)}" data-label="${escapeHtml(entry.display_name)}" data-key="${escapeHtml(baseName(entry.installed.path))}">${escapeHtml(tr("Load"))}</button>`
              : `<button class="btn btn-sm btn-ghost" data-download="${escapeHtml(entry.id)}" data-quant="${escapeHtml(entry.recommended_quant)}">${escapeHtml(tr("Download"))}</button>
            <button class="btn btn-sm btn-secondary" data-download="${escapeHtml(entry.id)}" data-quant="${escapeHtml(entry.recommended_quant)}" data-then-load="1">${escapeHtml(tr("Download and load"))}</button>`}
          </div>
        </div>`).join('') + (tooLarge ? `<p class="app-item-desc" style="margin-top:10px;"><button class="btn btn-sm btn-ghost" data-toggle-large="1">${escapeHtml(state.showLarge ? tr('Hide {0} models that are too large for this computer', tooLarge) : tr('Show {0} models that are too large for this computer', tooLarge))}</button></p>` : '');
    }

    // ---- search and files -------------------------------------------------------------------------
    const looksLikeRepo = (text) => /^[\w.-]+\/[\w.-]+$/.test(text) || /^https?:\/\/(www\.)?(huggingface\.co|hf\.co)\//.test(text) || /^hf:\/\//.test(text);

    function repoOf(text) {
      return text.replace(/^https?:\/\/(www\.)?(huggingface\.co|hf\.co)\//, '').replace(/^hf:\/\//, '').split(/[/:]/).slice(0, 2).join('/');
    }

    async function searchHf() {
      const text = $('hfRepoInput').value.trim();
      if (!text) { toast(tr('Type what to search for, or paste a repository.')); return; }
      if (looksLikeRepo(text)) { await showFiles(repoOf(text)); return; }
      const box = $('hfFilesBox');
      box.style.display = 'block';
      box.innerHTML = '<div class="app-item-desc">' + tr("Searching Hugging Face ...") + '</div>';
      const res = await apiFetch(`/api/studio/models/search?q=${encodeURIComponent(text)}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { box.innerHTML = `<div class="msg-error">${escapeHtml(data.error?.message || tr('The search failed.'))}</div>`; return; }
      const found = data.results || [];
      box.innerHTML = found.length ? `<div class="result-list">${found.map((r) => `
        <div class="catalog-row">
          <div class="catalog-name"><strong class="mono">${escapeHtml(r.id)}</strong><small>${escapeHtml(tr('{0} downloads · {1} likes', nf(r.downloads), nf(r.likes)))}</small></div>
          <div class="app-item-actions"><button class="btn btn-sm btn-secondary" data-inspect="${escapeHtml(r.id)}">${escapeHtml(tr("Files"))}</button></div>
        </div>`).join('')}</div>` : '<div class="app-item-desc">' + tr("Nothing found. Try other words.") + '</div>';
    }

    async function showFiles(repo) {
      $('hfRepoInput').value = repo;
      const box = $('hfFilesBox');
      box.style.display = 'block';
      box.innerHTML = `<div class="app-item-desc">${escapeHtml(tr('Reading the files of {0} ...', repo))}</div>`;
      const res = await apiFetch(`/api/studio/hf-files?repo=${encodeURIComponent(repo)}`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) { box.innerHTML = `<div class="msg-error">${escapeHtml(data.error?.message || tr('The repository could not be read.'))}</div>`; return; }
      const files = data.gguf_files || [];
      const fitMark = (fits) => (fits === true ? '<span class="fit fit-ok" title="' + escapeHtml(tr("Should fit into the memory that is free")) + '">' + tr("fits in memory") + '</span>'
        : fits === false ? '<span class="fit fit-no" title="' + escapeHtml(tr("May not fit into the memory that is free")) + '">' + tr("may not fit") + '</span>' : '');
      box.innerHTML = (files.length ? `
        <div class="app-item-desc" id="hfCard" style="margin-bottom:10px;white-space:pre-wrap;">${escapeHtml(tr("Reading the model card ..."))}</div>
        <div class="table-scroll"><table class="app-table"><thead><tr><th>${escapeHtml(repo)}</th><th>${escapeHtml(tr("Quality"))}</th><th>${escapeHtml(tr("Size"))}</th><th></th></tr></thead><tbody>
          ${files.map((f) => `<tr>
            <td class="mono">${escapeHtml(f.filename)} ${fitMark(f.fits)}</td>
            <td class="mono">${f.quant ? `<span class="quant-chip">${escapeHtml(f.quant)}</span>` : ''}</td>
            <td class="mono tabular">${formatBytes(f.size_bytes)}</td>
            <td class="nowrap">
              <button class="btn btn-xs btn-secondary" data-download="hf://${escapeHtml(repo)}/${escapeHtml(f.filename)}">${escapeHtml(tr("Download"))}</button>
              <button class="btn btn-xs btn-primary" data-download="hf://${escapeHtml(repo)}/${escapeHtml(f.filename)}" data-then-load="1">${escapeHtml(tr("Download and load"))}</button>
            </td></tr>`).join('')}
        </tbody></table></div>` : '<div class="app-item-desc">' + tr("This repository has no GGUF files.") + '</div>');
      if (files.length) {
        // the model card is read when the files are opened
        apiFetch(`/api/studio/hf-readme?repo=${encodeURIComponent(repo)}`).then((r) => r.json().then((d) => ({ ok: r.ok, d }))).then(({ ok, d }) => {
          const card = $('hfCard');
          if (!card) return;
          if (ok && d.summary) card.textContent = d.summary;
          else card.remove();
        }).catch(() => $('hfCard')?.remove());
      }
    }

    // ---- download with a progress bar -------------------------------------------------------------------
    // The queue lives in the server, so the list is the same after a page reload; this code only shows it.
    const baseName = (p) => String(p || '').split(/[\\/]/).pop();
    const fmtDuration = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.round(s)} s`);
    let downloadsPolling = false;
    let seenDone = null;

    async function fetchDownloads() {
      const d = await (await apiFetch('/api/studio/models/progress')).json();
      state.downloads = d.downloads || [];
      return state.downloads;
    }

    function renderDownloads() {
      const list = state.downloads || [];
      $('downloadsCard').style.display = list.length ? '' : 'none';
      const label = { queued: tr('Waiting'), running: tr('Downloading'), paused: tr('Paused'), failed: tr('Failed'), done: tr('Done') };
      $('downloadList').innerHTML = list.map((d) => {
        const pct = d.total ? Math.min(100, (d.written / d.total) * 100) : 0;
        const running = d.state === 'running';
        const eta = d.eta_seconds ? tr(' · about {0} left', fmtDuration(d.eta_seconds)) : '';
        const detail = running && d.file
          ? (d.total ? tr('{0}% · {1} of {2} · {3} MB/s', uiFormatNumber(Math.round(pct)), formatBytes(d.written), formatBytes(d.total), uiFormatNumber(Number(d.mb_per_s || 0))) : `${formatBytes(d.written)} · ${uiFormatNumber(Number(d.mb_per_s || 0))} MB/s`) + eta
          : running ? (d.attempt > 1 ? tr('Connection lost, continuing (attempt {0} of {1}) ...', uiFormatNumber(Number(d.attempt)), uiFormatNumber(Number(d.max_attempts || 0))) : tr('Starting ...'))
          : d.state === 'failed' ? d.error : '';
        const buttons = [];
        if (d.state === 'running' || d.state === 'queued') buttons.push(['pause', tr('Pause')]);
        if (d.state === 'paused') buttons.push(['resume', tr('Resume')]);
        if (d.state === 'failed') buttons.push(['resume', tr('Try again')]);
        buttons.push(d.state === 'done' || d.state === 'failed' ? ['clear', tr('Remove from list')] : ['cancel', tr('Cancel')]);
        return `<div class="app-card-item column">
          <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;width:100%;">
            <div class="app-item-info"><div class="app-item-title mono">${escapeHtml(d.model)}${d.quant ? ` <span class="quant-chip">${escapeHtml(d.quant)}</span>` : ''}</div>
              <div class="app-item-desc">${label[d.state] || d.state}${detail ? ` · ${escapeHtml(detail)}` : ''}</div></div>
            <div class="app-item-actions">${buttons.map(([action, text]) => `<button class="btn btn-xs btn-outline" data-dl-action="${action}" data-dl-id="${d.id}">${text}</button>`).join('')}</div>
          </div>
          ${running && d.total ? `<div class="dl-track" style="width:100%;"><i style="width:${pct.toFixed(1)}%"></i></div>` : ''}
        </div>`;
      }).join('');
    }

    /** Follows the queue until nothing is running or waiting. */
    async function pollDownloads() {
      if (downloadsPolling) return;
      downloadsPolling = true;
      let misses = 0;
      try {
        for (;;) {
          try {
            const list = await fetchDownloads();
            misses = 0;
            renderDownloads();
            const done = new Set(list.filter((d) => d.state === 'done').map((d) => d.id));
            if (seenDone && [...done].some((id) => !seenDone.has(id))) { toast(tr('Download finished')); refreshHub(); }
            seenDone = done;
            if (!list.some((d) => d.state === 'running' || d.state === 'queued')) break;
          } catch { if (++misses > 40) break; }
          await sleep(800);
        }
      } finally { downloadsPolling = false; }
    }

    async function downloadModel(spec, quant, thenLoad) {
      const res = await apiFetch('/api/studio/models/pull', { method: 'POST', body: { model: spec, quant: quant || '' } });
      const started = await res.json().catch(() => ({}));
      if (!res.ok) { toast(started.error?.message || tr('The download could not be started.')); return false; }
      toast(tr('Added to the downloads'));
      await fetchDownloads().catch(() => {});
      renderDownloads();
      pollDownloads();
      if (!thenLoad) return true;
      // wait for this download, then load it
      for (;;) {
        await sleep(900);
        const entry = (await fetchDownloads().catch(() => state.downloads)).find((d) => d.id === started.id);
        if (!entry) return false; // cancelled
        if (entry.state === 'failed') { toast(entry.error || tr('The download failed.')); return false; }
        if (entry.state === 'done') { await refreshHub(); await loadModel(entry.reference || spec, spec, baseName(entry.model_path)); return true; }
      }
    }

    // the start screen offers the recommended model; it calls this
    window.fllmDownloadModel = downloadModel;
    window.fllmRefreshHub = refreshHub;

    // ---- switching the loaded model ---------------------------------------------------------------------------
    const optionFields = {
      context: 'optContext', gpu_layers: 'optGpuLayers', threads: 'optThreads', kv_cache_type: 'optKv',
      max_seqs: 'optSeqs', device: 'optDevice', npu_mode: 'optNpuMode', speculative: 'optSpeculative',
      draft_model: 'optDraftModel', speculative_tokens: 'optSpecTokens', speculative_window: 'optSpecWindow',
      gpu_memory_utilization: 'optGpuUtil', tensor_parallel: 'optTensorParallel', expert_cache_mb: 'optExpertCache',
      direct_load: 'optDirectLoad', lora: 'optLora', multi_step: 'optMultiStep',
    };
    // the NPU choice only matters when the model runs on the NPU
    function syncNpuMode() {
      const onNpu = /^(npu|openvino)/.test($('optDevice').value);
      for (const id of ['optNpuMode', 'optNpuModeLabel']) $(id).style.display = onNpu ? '' : 'none';
    }
    $('optDevice').addEventListener('change', syncNpuMode);

    // speculative decoding: the choices that go with the mode (the texts are in sampler.js)
    function syncSpeculative() {
      const mode = $('optSpeculative').value;
      const show = (ids, on) => ids.forEach((id) => { if ($(id)) $(id).style.display = on ? '' : 'none'; });
      const needsDraft = mode === 'draft' || mode === 'dspine' || mode === 'dflash';
      const optHead = mode === 'eagle' || mode === 'eagle3' || mode === 'medusa';
      show(['optDraftModelLabel'], needsDraft || optHead);
      if ($('optDraftRow')) $('optDraftRow').style.display = (needsDraft || optHead) ? 'flex' : 'none';
      show(['optSpecTokensLabel', 'optSpecTokens'], mode === 'lookup' || mode === 'suffix' || needsDraft || optHead);
      show(['optSpecWindowLabel', 'optSpecWindow'], mode === 'lookup');
      const note = speculativeNote(mode);
      $('optSpeculativeNote').textContent = note;
      show(['optSpeculativeNote'], Boolean(note));
    }
    $('optSpeculative').addEventListener('change', syncSpeculative);

    /** The downloaded models that can serve as a draft model, the smallest first. */
    function fillDraftChoices(selected) {
      const hub = state.modelsHub || {};
      const files = [...(hub.local || []), ...(hub.cached || []).filter((c) => /\.gguf$/i.test(c.path || ''))];
      const seen = new Set();
      const rows = files.filter((f) => f.path && !seen.has(f.path) && seen.add(f.path)).sort((a, b) => (a.size_bytes || 0) - (b.size_bytes || 0));
      $('optDraftModel').innerHTML = `<option value="">${tr('Choose a model')}</option>${rows.map((f) => `<option value="${escapeHtml(f.path)}">${escapeHtml(f.name || baseName(f.path))} (${formatBytes(f.size_bytes)})</option>`).join('')}`;
      if (selected) $('optDraftModel').value = selected;
    }

    // any GGUF file on the computer can be the draft model; the server checks that it is smaller and has the same vocabulary
    $('btnBrowseDraft').addEventListener('click', async () => {
      const path = await browse('model');
      if (!path) return;
      const select = $('optDraftModel');
      if (![...select.options].some((o) => o.value === path)) {
        const option = document.createElement('option');
        option.value = path;
        option.textContent = baseName(path);
        select.appendChild(option);
      }
      select.value = path;
    });
    $('btnBrowseLora')?.addEventListener('click', async () => {
      const path = await browse('model');
      if (path && $('optLora')) $('optLora').value = path;
    });

    function readOptions() {
      const out = {};
      // a path keeps its case
      for (const [key, id] of Object.entries(optionFields)) {
        if (!$(id)) continue;
        const val = $(id).value.trim();
        out[key] = ((key === 'draft_model' || key === 'lora') ? val : val.toLowerCase()) || null;
      }
      return out;
    }

    /** Restarts the server and reloads the page when it is back. `done(status)` tells whether the restart has finished. */
    async function waitForRestart(done, waiting) {
      let sawDown = false;
      const started = Date.now();
      while (Date.now() - started < 240000) {
        await sleep(400);
        try {
          const r = await fetch('/api/studio/status', { cache: 'no-store' });
          if (r.ok) {
            const d = await r.json();
            if (sawDown || done(d) || d.setup_error) { location.reload(); return; }
          }
        } catch { sawDown = true; }
        $('switchText').textContent = sawDown ? waiting : tr('Stopping the old server ...');
      }
      $('switchTitle').textContent = tr("The server did not come back");
      $('switchText').textContent = tr("Check the terminal where fLLM runs. If it stopped, start it again, then reload this page.");
    }

    /** What the server found out about a model on this computer (format, size, heads for multi-token prediction); `null` for a download. */
    async function modelFactsFor(reference) {
      if (!reference || /^(hf|https?):/i.test(reference) || !/^([A-Za-z]:[\\/]|[\\/]|~)/.test(reference)) return null;
      try {
        const res = await apiFetch('/api/studio/models/inspect', { method: 'POST', body: { path: reference } });
        return res.ok ? await res.json() : null;
      } catch { return null; }
    }

    /**
     * The facts at the top of the load dialog, and the multi-token prediction choice that goes with them: found heads are offered with one
     * click, a model without heads says so and cannot select the mode.
     */
    function showLoadFacts(facts) {
      const box = $('loadFacts');
      const mtpOption = [...$('optSpeculative').options].find((o) => o.value === 'mtp');
      mtpOption.disabled = false;
      mtpOption.textContent = tr("Multi-token prediction (models with built-in heads)");
      if (!facts || !facts.ok) { box.style.display = 'none'; box.innerHTML = ''; return; }
      const rows = factRows(facts).map(([k, v]) => `<dt>${escapeHtml(tr(k))}</dt><dd class="mono">${escapeHtml(tr(v))}</dd>`).join('');
      const usable = facts.mtp === true && !facts.speculation_blocked;
      box.innerHTML = `<dl class="mp-facts">${rows}</dl><p class="app-item-desc mp-mtp">${escapeHtml(tr(mtpSummary(facts)))}</p>`
        + (usable ? '<button type="button" class="btn btn-sm btn-secondary" id="btnUseMtp">' + tr("Use the prediction heads") + '</button>' : '');
      box.style.display = '';
      if (facts.mtp === false || facts.speculation_blocked) {
        mtpOption.disabled = true;
        mtpOption.textContent = tr("Multi-token prediction (not available for this model)");
      }
      const use = $('btnUseMtp');
      if (use) use.addEventListener('click', () => { $('loadAdvanced').open = true; $('optSpeculative').value = 'mtp'; syncSpeculative(); $('optSpeculative').focus(); });
    }

    /** Re-computes the memory estimate under the load options whenever one of them changes. */
    let loadFactsNow = null;
    function refreshEstimate() {
      const box = $('optVramEstimate');
      if (!box) return;
      const opts = {};
      for (const [name, id] of Object.entries(optionFields)) opts[name] = $(id) ? $(id).value : '';
      const text = estimateText(loadEstimate(loadFactsNow, opts, state.modelsHub?.available_memory_bytes));
      box.textContent = text;
      box.style.display = text ? '' : 'none';
    }
    for (const id of ['optContext', 'optKv', 'optSeqs', 'optDevice', 'optGpuLayers']) {
      if ($(id)) { $(id).addEventListener('input', refreshEstimate); $(id).addEventListener('change', refreshEstimate); }
    }

    /** Asks how to load the model (with the advanced options), then restarts the server with it. `key` finds the options saved for the model. */
    async function loadModel(reference, label, key) {
      const saved = state.modelsHub?.model_options?.[key] || {};
      const facts = await modelFactsFor(reference);
      loadFactsNow = facts;
      fillDraftChoices(saved.draft_model);
      for (const [name, id] of Object.entries(optionFields)) {
        if ($(id)) $(id).value = saved[name] ?? '';
      }
      refreshEstimate();
      if ($('autoTuneReason')) { $('autoTuneReason').style.display = 'none'; $('autoTuneReason').textContent = ''; }
      if ($('btnAutoTuneLoad')) {
        $('btnAutoTuneLoad').onclick = async () => {
          $('btnAutoTuneLoad').disabled = true;
          try {
            const res = await apiFetch('/api/studio/models/autotune', { method: 'POST', body: { model: reference } });
            const tuned = await res.json().catch(() => ({}));
            if (!res.ok) throw new Error(tuned.error?.message || `HTTP ${res.status}`);
            const opts = tuned.options || {};
            for (const [name, id] of Object.entries(optionFields)) {
              if ($(id) && opts[name] !== undefined && opts[name] !== null) $(id).value = String(opts[name]);
            }
            $('loadAdvanced').open = true;
            syncNpuMode();
            syncSpeculative();
            if ($('autoTuneReason') && tuned.reason) {
              $('autoTuneReason').textContent = tuned.reason;
              $('autoTuneReason').style.display = '';
            }
          } catch (err) {
            toast(err.message || tr('Auto-tune failed.'));
          } finally {
            $('btnAutoTuneLoad').disabled = false;
          }
        };
      }
      showLoadFacts(facts);
      syncSpeculative();
      $('loadAdvanced').open = Object.values(saved).some((v) => v !== null && v !== undefined);
      await fillDeviceChoices(saved.device);
      syncNpuMode();
      $('loadOptionsTitle').textContent = tr("Load this model?");
      $('loadOptionsText').textContent = tr("The server restarts with {0}. This takes a few seconds; your chats stay in this browser.", label || reference);
      $('loadOptionsError').style.display = 'none';
      $('loadOptionsModal').classList.add('open');
      const before = state.status?.model?.name;
      try {
        for (;;) {
          const go = await new Promise((resolve) => { $('loadOptionsOk').onclick = () => resolve(true); $('loadOptionsCancel').onclick = () => resolve(false); });
          if (!go) return;
          const body = { model: reference };
          if ($('loadAdvanced').open) body.options = readOptions();
          $('loadOptionsOk').disabled = true;
          $('loadOptionsOk').textContent = tr("Preparing ...");
          const res = await apiFetch('/api/studio/models/load', { method: 'POST', body });
          const data = await res.json().catch(() => ({}));
          $('loadOptionsOk').disabled = false;
          $('loadOptionsOk').textContent = tr("Load");
          if (res.ok) break;
          $('loadOptionsError').textContent = data.error?.message || tr('The model could not be loaded.');
          $('loadOptionsError').style.display = '';
        }
      } finally {
        $('loadOptionsOk').disabled = false;
        $('loadOptionsOk').textContent = tr("Load");
        $('loadOptionsModal').classList.remove('open');
      }
      $('switchTitle').textContent = tr("Switching model");
      $('switchText').textContent = tr("The server restarts with the new model ...");
      $('switchOverlay').classList.add('open');
      await waitForRestart((d) => d.model?.name !== before, tr('Loading the model ...'));
    }

    /**
     * The app started without a model but knows the last one: load it now, and send the message that asked for it as soon as the page is
     * back. `text` is kept across the restart in the session storage of this tab.
     */
    async function loadLastModelFor(text, surface) {
      const reference = state.status?.last_model || startPlan(state.modelsHub, '').primary?.ref;
      if (!reference) return false;
      sessionStorage.setItem('fllm.pendingSend', JSON.stringify({ text, surface }));
      $('switchTitle').textContent = tr("Loading the model");
      $('switchText').textContent = tr("{0} loads now. Your message is sent when it is ready ...", baseName(reference));
      $('switchOverlay').classList.add('open');
      const res = await apiFetch('/api/studio/models/load', { method: 'POST', body: { model: reference } });
      if (!res.ok) {
        sessionStorage.removeItem('fllm.pendingSend');
        $('switchOverlay').classList.remove('open');
        toast((await res.json().catch(() => ({}))).error?.message || tr('The model could not be loaded.'));
        return false;
      }
      await waitForRestart((d) => !d.setup, tr('Loading the model ...'));
      return true;
    }
    window.fllmLoadLastModelFor = loadLastModelFor;

    /** Loads a model that is on this computer with its saved options (one click from the start screen). */
    window.fllmLoadModelNow = async (reference, title) => {
      $('switchTitle').textContent = tr("Loading the model");
      $('switchText').textContent = tr("{0} loads now. This takes a few seconds ...", title || baseName(reference));
      $('switchOverlay').classList.add('open');
      const res = await apiFetch('/api/studio/models/load', { method: 'POST', body: { model: reference } });
      if (!res.ok) {
        $('switchOverlay').classList.remove('open');
        toast((await res.json().catch(() => ({}))).error?.message || tr('The model could not be loaded.'));
        return false;
      }
      await waitForRestart((d) => !d.setup, tr('Loading the model ...'));
      return true;
    };

    async function unloadModel() {
      const ok = await askDialog({ title: tr('Unload the model?'), text: tr('The model is removed from memory. You can load it again from Models.'), ok: tr('Unload') });
      if (!ok) return;
      const res = await apiFetch('/api/studio/models/unload', { method: 'POST' });
      if (!res.ok) { toast((await res.json().catch(() => ({}))).error?.message || tr('The model could not be unloaded.')); return; }
      $('switchTitle').textContent = tr("Unloading the model");
      $('switchText').textContent = tr("The server restarts without a model ...");
      $('switchOverlay').classList.add('open');
      await waitForRestart((d) => Boolean(d.setup), tr('Almost done ...'));
    }

    // ---- Hugging Face account ------------------------------------------------------------------------------
    async function refreshAccount() {
      try {
        const d = await (await apiFetch('/api/studio/hf-account')).json();
        $('hfAccountText').textContent = d.signed_in
          ? tr('Signed in as {0}{1}.', d.name, d.source === 'environment' ? tr(' (token from the environment)') : '')
          : (d.error ? tr('The saved token does not work: {0}', d.error || '') : tr("Not signed in. Public models need no account."));
        $('btnHfSignOut').style.display = d.signed_in && d.source === 'saved' ? '' : 'none';
      } catch { $('hfAccountText').textContent = tr("The account could not be checked."); }
    }

    // ---- updates -------------------------------------------------------------------------------------------------
    async function checkUpdate() {
      try {
        const d = await (await apiFetch('/api/studio/update')).json();
        state.update = d;
        const canInstall = Boolean(d.installer);
        $('updateCard').style.display = d.newer ? '' : 'none';
        if (d.newer) {
          $('updateText').textContent = tr("Version {0} is available (you have {1}).{2}", d.latest, d.current, canInstall ? '' : tr(' There is no installer for this system yet; open the release page.'));
          $('btnUpdateInstall').style.display = canInstall ? '' : 'none';
        }
        const i = d.install || {};
        $('updateProgress').textContent = i.state === 'downloading' ? tr('Downloading {0} of {1} ...', formatBytes(i.written), formatBytes(i.total || 0))
          : i.state === 'started' ? tr('The installer has started. Close fLLM and follow its steps.')
          : i.state === 'failed' ? tr('Failed: {0}', i.error) : '';
        return i.state;
      } catch { return 'idle'; }
    }
    // ---- events ---------------------------------------------------------------------------------------------------
    $('hubSearchInput').addEventListener('input', renderHub);
    $('btnCopyDiag').addEventListener('click', () => { navigator.clipboard.writeText($('computerDetails').textContent).then(() => toast('Copied')); });
    $('btnRefreshHub').addEventListener('click', refreshHub);
    // the card on the Models page hands what was typed to the dialog, which says what it found before anything is added
    async function addLocal() {
      const typed = $('localPathInput').value;
      $('localPathInput').value = '';
      window.fllmChooseModel(typed);
    }
    $('btnAddLocal').addEventListener('click', addLocal);

    /** Opens the file or folder dialog of the operating system; `null` when it was closed or cannot be shown. */
    async function browse(kind) {
      const res = await apiFetch('/api/studio/pick-file', { method: 'POST', body: { kind } });
      const d = await res.json().catch(() => ({}));
      if (!res.ok) { toast(d.error?.message || tr('The file dialog could not be opened.')); return null; }
      return d.path || null;
    }
    $('btnBrowseLocal').addEventListener('click', () => window.fllmChooseModel($('localPathInput').value));

    // ---- Settings: models folder, idle unload, logs, speed test ---------------------------------------------
    async function loadModelSettings() {
      try {
        const d = await (await apiFetch('/api/studio/settings')).json();
        $('inpModelsDir').value = d.models_dir || '';
        $('inpIdleMinutes').value = d.idle_unload_minutes || 0;
        $('chkLoadOnStart').checked = Boolean(d.load_on_start);
        $('modelsDirActive').textContent = tr("Models in use now: {0}", d.models_dir_active);
        if ($('dataDirActive')) $('dataDirActive').textContent = tr("Settings and notes: {0}", d.data_dir);
        $('inpModelsDir').placeholder = d.models_dir_default ? tr('Default: {0}', d.models_dir_default) : tr('Default folder');
      } catch { /* the server is restarting */ }
    }
    async function saveSettings(body, message) {
      const res = await apiFetch('/api/studio/settings', { method: 'POST', body });
      const d = await res.json().catch(() => ({}));
      if (!res.ok) { toast(d.error?.message || tr('The setting could not be saved.')); return; }
      toast(message);
      loadModelSettings();
    }
    $('btnSaveModelsDir').addEventListener('click', () => saveSettings({ models_dir: $('inpModelsDir').value }, tr('Models folder saved. New downloads go there.')));
    $('btnBrowseModelsDir').addEventListener('click', async () => {
      const path = await browse('folder');
      if (path) $('inpModelsDir').value = path;
    });
    $('chkLoadOnStart').addEventListener('change', () => saveSettings({ load_on_start: $('chkLoadOnStart').checked }, $('chkLoadOnStart').checked ? tr("The last model loads when the app starts.") : tr("The last model loads with your first message.")));
    $('btnSaveIdle').addEventListener('click', () => saveSettings({ idle_unload_minutes: Number($('inpIdleMinutes').value || 0) }, 'Saved'));
    $('btnUnloadSettings').addEventListener('click', () => (state.setup ? toast(tr('No model is loaded.')) : unloadModel()));

    async function refreshLogs() {
      try {
        const d = await (await apiFetch('/api/studio/logs?lines=300')).json();
        const box = $('preLogs');
        const atEnd = box.scrollTop + box.clientHeight >= box.scrollHeight - 8;
        box.textContent = (d.lines || []).join('\n') || tr("Nothing has been logged yet.");
        if (atEnd) box.scrollTop = box.scrollHeight;
      } catch { $('preLogs').textContent = tr("The logs could not be read."); }
    }
    $('btnRefreshLogs').addEventListener('click', refreshLogs);
    $('btnCopyLogs').addEventListener('click', () => { navigator.clipboard.writeText($('preLogs').textContent).then(() => toast('Copied')); });
    $('settingsMenuNav').addEventListener('click', (e) => {
      const pane = e.target.closest('[data-spane]')?.dataset.spane;
      if (pane === 'models') loadModelSettings();
      if (pane === 'logs') refreshLogs();
    });

    const benchSpeedTest = async () => {
      if (state.setup) { toast(tr('Load a model first.')); return; }
      const button = $('btnSpeedTest');
      const out = $('speedTestResult');
      button.disabled = true;
      out.textContent = tr("Testing, this takes a few seconds ...");
      try {
        const text = 'The quick brown fox jumps over the lazy dog. '.repeat(24);
        const res = await apiFetch('/v1/chat/completions', { method: 'POST', body: {
          model: state.status?.model?.name, stream: false, temperature: 0, max_tokens: 64,
          messages: [{ role: 'user', content: `${text}\nNow write a short story about a fox.` }],
        } });
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.error?.message || tr('The test failed.'));
        const t = d.timings || {};
        if (!state.hardware) { try { state.hardware = await (await apiFetch('/api/studio/hardware')).json(); } catch { /* shown without the device name */ } }
        const device = state.status?.model?.load_options?.device || 'auto';
        const hw = state.hardware;
        const deviceName = device === 'auto' ? (hw?.devices || []).find((x) => x.id === hw.auto_choice)?.name : device;
        const rate = (value) => (Number(value) > 0 ? `${Number(value).toFixed(1)} tok/s` : 'n/a');
        const ttft = Number(t.prompt_ms) > 0 ? `${Math.round(t.prompt_ms)} ms TTFT · ` : '';
        out.textContent = tr("{0}Prompt: {1} ({2} tok) · Decode: {3} ({4} tok) · Device: {5}.", ttft, rate(t.prompt_per_second), nf(t.prompt_n), rate(t.predicted_per_second), nf(t.predicted_n), deviceName || device);
      } catch (e) {
        out.textContent = tr("The speed test failed: {0}", e.message);
      } finally { button.disabled = false; }
    };
    $('btnSpeedTest').addEventListener('click', benchSpeedTest);
    $('btnBrowseConvSrc')?.addEventListener('click', async () => {
      const path = await browse('model');
      if (path && $('convSourceInput')) $('convSourceInput').value = path;
    });
    async function pollConvertJob() {
      const stEl = $('convStatusText');
      for (;;) {
        await sleep(1000);
        try {
          const r = await apiFetch('/api/studio/models/convert/status');
          if (!r.ok) return;
          const s = await r.json();
          if (stEl) {
            stEl.textContent = s.status === 'done'
              ? tr('Done ({0}): {1} tensors · {2} -> {3}', s.architecture || s.quant, s.tensors, formatBytes(s.bytes_written || 0), s.output)
              : s.status === 'error'
                ? tr('Error: {0}', s.error || tr('conversion failed'))
                : tr('Running ({0}): {1} -> {2} ...', s.quant, s.source, s.output);
          }
          if (!s.running) {
            if ($('btnStartConvert')) $('btnStartConvert').disabled = false;
            if (s.status === 'done') { toast(tr('Conversion finished')); refreshHub(); }
            return;
          }
        } catch { return; }
      }
    }
    $('btnStartConvert')?.addEventListener('click', async () => {
      const source = $('convSourceInput')?.value.trim();
      if (!source) { toast(tr('Choose a source model folder or .gguf file first.')); return; }
      const quant = $('convQuantSel')?.value || 'q4_k_m';
      const output = $('convOutputInput')?.value.trim() || undefined;
      const spec_head = $('convSpecHeadSel')?.value || undefined;
      $('btnStartConvert').disabled = true;
      if ($('convStatusText')) $('convStatusText').textContent = tr("Starting pure-Rust conversion / quantization ...");
      try {
        const res = await apiFetch('/api/studio/models/convert', { method: 'POST', body: { source, quant, output, spec_head } });
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.error?.message || `HTTP ${res.status}`);
        pollConvertJob();
      } catch (e) {
        if ($('convStatusText')) $('convStatusText').textContent = tr('Error: {0}', e.message);
        $('btnStartConvert').disabled = false;
      }
    });
    $('localPathInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') addLocal(); });
    $('btnHfSave').addEventListener('click', async () => {
      const res = await apiFetch('/api/studio/hf-account', { method: 'POST', body: { token: $('hfTokenInput').value } });
      const d = await res.json().catch(() => ({}));
      if (!res.ok) { toast(d.error?.message || tr('The token was not accepted.')); return; }
      $('hfTokenInput').value = '';
      toast(d.signed_in ? tr('Signed in as {0}', d.name) : tr('Signed out'));
      refreshAccount();
    });
    $('btnHfSignOut').addEventListener('click', async () => {
      await apiFetch('/api/studio/hf-account', { method: 'POST', body: { token: '' } });
      refreshAccount();
    });
    const openPage = (url) => apiFetch('/api/studio/open-url', { method: 'POST', body: { url } });
    $('btnHfTokenPage').addEventListener('click', () => openPage('https://huggingface.co/settings/tokens'));
    $('btnUpdatePage').addEventListener('click', () => openPage(state.update?.page || 'https://github.com/Marco-Lu2508/fLLM/releases'));
    $('btnUpdateInstall').addEventListener('click', async () => {
      const res = await apiFetch('/api/studio/update/install', { method: 'POST' });
      if (!res.ok) { toast((await res.json().catch(() => ({}))).error?.message || tr('The download could not be started.')); return; }
      while ((await checkUpdate()) === 'downloading') await sleep(800);
    });
    $('btnSearchHf').addEventListener('click', searchHf);
    $('hfRepoInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') searchHf(); });
    $('surface-hub').addEventListener('click', async (e) => {
      if (e.target.closest('[data-use-model]')) { switchSurface('chat'); return; }
      if (e.target.closest('[data-unload]')) { await unloadModel(); return; }
      const dlAction = e.target.closest('[data-dl-action]');
      if (dlAction) {
        const res = await apiFetch('/api/studio/models/downloads', { method: 'POST', body: { id: Number(dlAction.dataset.dlId), action: dlAction.dataset.dlAction } });
        if (!res.ok) toast((await res.json().catch(() => ({}))).error?.message || tr('That did not work.'));
        await fetchDownloads().catch(() => {});
        renderDownloads();
        pollDownloads();
        return;
      }
      if (e.target.closest('[data-toggle-large]')) { state.showLarge = !state.showLarge; renderHub(); return; }
      const inspect = e.target.closest('[data-inspect]');
      if (inspect) { await showFiles(inspect.dataset.inspect); return; }
      const dl = e.target.closest('[data-download]');
      if (dl) { await downloadModel(dl.dataset.download, dl.dataset.quant, Boolean(dl.dataset.thenLoad)); return; }
      const load = e.target.closest('[data-load]');
      if (load) { await loadModel(load.dataset.load, load.dataset.label || load.dataset.load, load.dataset.key); return; }
      const delLocal = e.target.closest('[data-del-local]');
      const addFound = e.target.closest('[data-add-found]');
      if (addFound) { await apiFetch('/api/studio/models/local', { method: 'POST', body: { path: addFound.dataset.addFound } }); refreshHub(); return; }
      if (delLocal) { await apiFetch('/api/studio/models/local', { method: 'DELETE', body: { path: delLocal.dataset.delLocal } }); refreshHub(); return; }
      const del = e.target.closest('[data-del-cache]');
      if (del) {
        if (!(await askDialog({ title: tr('Delete this download?'), text: tr('{0} is removed from the model cache.', del.dataset.delCache), ok: tr('Delete'), danger: true }))) return;
        const res = await apiFetch('/api/studio/models/cache', { method: 'DELETE', body: { name: del.dataset.delCache } });
        if (res.ok) { toast(tr('Deleted from the cache')); refreshHub(); }
        else toast((await res.json().catch(() => ({}))).error?.message || tr('Could not delete it.'));
      }
    });
