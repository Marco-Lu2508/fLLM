    // ==========================================================================
    // Create Studio: Pure-Rust Image/Video, Model Arena, and Fine-Tune Recipes
    // ==========================================================================
    const createState = {
      tab: 'image',
      arenaVotes: { A: 0, B: 0, tie: 0 },
    };

    function switchCreateTab(tab) {
      createState.tab = tab;
      document.querySelectorAll('#createTabSeg button').forEach((b) => {
        b.classList.toggle('active', b.dataset.createTab === tab);
      });
      ['image', 'video', 'arena', 'recipes'].forEach((p) => {
        const el = $(`createPane-${p}`);
        if (el) el.style.display = p === tab ? 'flex' : 'none';
      });
      if (tab === 'image' || tab === 'video') refreshCreateGallery();
    }

    async function refreshCreateGallery() {
      const box = $('createGalleryGrid');
      if (!box) return;
      try {
        const res = await apiFetch('/api/studio/media');
        if (!res.ok) return;
        const data = await res.json();
        const items = data.items || [];
        if (!items.length) {
          box.innerHTML = '<div class="app-item-desc">No generated images or videos yet.</div>';
          return;
        }
        box.innerHTML = items.map((it) => {
          const url = `/api/studio/media/file/${encodeURIComponent(it.file)}`;
          const isGif = it.file.endsWith('.gif');
          const isAvi = it.file.endsWith('.avi');
          const preview = isAvi
            ? `<div class="mono" style="padding:12px;border-radius:var(--r-sm);background:var(--surface-2);font-size:11.5px;">AVI · <a href="${url}" download="${escapeHtml(it.file)}">Download</a></div>`
            : `<img src="${url}" alt="${escapeHtml(it.prompt || it.file)}" style="width:100%;max-height:180px;object-fit:contain;border-radius:var(--r-sm);background:var(--surface-2);">`;
          return `
            <div style="border:1px solid var(--border);border-radius:var(--r-md);padding:10px;display:flex;flex-direction:column;gap:6px;">
              ${preview}
              <div style="font-size:12px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(it.prompt || '')}">${escapeHtml(it.prompt || it.file)}</div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                <span class="quant-chip">${escapeHtml(it.size || it.kind || (isGif ? 'gif' : 'png'))}</span>
                <div style="display:flex;gap:4px;">
                  <a class="btn btn-xs btn-outline" href="${url}" download="${escapeHtml(it.file)}">Save</a>
                  <button class="btn btn-xs btn-danger-text" data-del-media="${escapeHtml(it.file)}">Delete</button>
                </div>
              </div>
            </div>
          `;
        }).join('');
      } catch {
        // leave existing view untouched when server is booting
      }
    }

    async function runCreateMedia(kind) {
      const prefix = kind === 'video' ? 'vid' : 'img';
      const prompt = $(`${prefix}Prompt`).value.trim();
      if (!prompt) { toast('Enter a prompt first.'); return; }
      const negative_prompt = $(`${prefix}NegPrompt`).value.trim();
      const checkpoint = $(`${prefix}Checkpoint`).value.trim();
      const size = $(`${prefix}Size`).value;
      const steps = parseInt($(`${prefix}Steps`).value, 10) || (kind === 'video' ? 12 : 16);
      const cfg_scale = parseFloat($(`${prefix}Cfg`).value) || 5.0;
      const seed = parseInt($(`${prefix}Seed`).value, 10) || 42;
      const btn = $(`${prefix}GenerateBtn`);
      const out = $(`${prefix}OutputBox`);
      btn.disabled = true;
      out.innerHTML = '<div class="app-item-desc">Generating in pure Rust…</div>';
      try {
        const body = { prompt, negative_prompt, size, steps, cfg_scale, seed };
        if (checkpoint) body.model = checkpoint;
        if (kind === 'video') {
          body.frames = parseInt($('vidFrames').value, 10) || 12;
          body.fps = parseInt($('vidFps').value, 10) || 8;
        }
        const endpoint = kind === 'video' ? '/v1/videos/generations' : '/v1/images/generations';
        const res = await apiFetch(endpoint, { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) {
          out.innerHTML = `<div class="msg-error">${escapeHtml(data.error?.message || 'Generation failed')}</div>`;
          return;
        }
        const entry = (data.data || [])[0] || {};
        if (kind === 'video') {
          const gifUrl = entry.url || entry.gif_url || '';
          const aviUrl = entry.avi_url || '';
          out.innerHTML = `
            <div style="display:flex;flex-direction:column;gap:8px;">
              ${gifUrl ? `<img src="${gifUrl}" alt="Generated video" style="max-width:100%;max-height:320px;object-fit:contain;border-radius:var(--r-md);border:1px solid var(--border);">` : ''}
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="mono" style="font-size:12px;">${escapeHtml(`${entry.width || ''}x${entry.height || ''} · ${entry.frames || ''} frames @ ${entry.fps || ''} fps · ${entry.device || 'cpu'} · ${entry.elapsed_ms || 0} ms`)}</span>
                ${gifUrl ? `<a class="btn btn-sm btn-outline" href="${gifUrl}" download>Download GIF</a>` : ''}
                ${aviUrl ? `<a class="btn btn-sm btn-outline" href="${aviUrl}" download>Download AVI (MJPG)</a>` : ''}
              </div>
            </div>
          `;
        } else {
          const src = entry.b64_json ? `data:image/png;base64,${entry.b64_json}` : entry.url;
          out.innerHTML = `
            <div style="display:flex;flex-direction:column;gap:8px;">
              <img src="${src}" alt="Generated image" style="max-width:100%;max-height:340px;object-fit:contain;border-radius:var(--r-md);border:1px solid var(--border);">
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="mono" style="font-size:12px;">${escapeHtml(`${entry.family || 'native-dit'} · ${entry.device || 'cpu'} · ${entry.elapsed_ms || 0} ms`)}</span>
                ${entry.url ? `<a class="btn btn-sm btn-outline" href="${entry.url}" download>Download PNG</a>` : ''}
              </div>
            </div>
          `;
        }
        refreshCreateGallery();
      } catch (e) {
        out.innerHTML = `<div class="msg-error">${escapeHtml(String(e))}</div>`;
      } finally {
        btn.disabled = false;
      }
    }

    async function runArenaSide(prompt, model, temperature) {
      const t0 = performance.now();
      const body = {
        messages: [{ role: 'user', content: prompt }],
        temperature,
        max_tokens: 512,
        stream: false,
      };
      if (model) body.model = model;
      const res = await apiFetch('/v1/chat/completions', { method: 'POST', body });
      const data = await res.json();
      const elapsed = Math.max(1, Math.round(performance.now() - t0));
      if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
      const text = data.choices?.[0]?.message?.content || '';
      const tokens = data.usage?.completion_tokens || 0;
      const tok_s = tokens ? ((tokens * 1000) / elapsed).toFixed(1) : '0.0';
      return { text, elapsed, tokens, tok_s, model: data.model || model || 'active' };
    }

    async function runCreateArena() {
      const prompt = $('arenaPromptInput').value.trim();
      if (!prompt) { toast('Enter an Arena prompt first.'); return; }
      const modelA = $('arenaModelA').value.trim();
      const tempA = parseFloat($('arenaTempA').value);
      const modelB = $('arenaModelB').value.trim();
      const tempB = parseFloat($('arenaTempB').value);
      const btn = $('arenaRunBtn');
      btn.disabled = true;
      $('arenaOutA').textContent = 'Running Side A…';
      $('arenaOutB').textContent = 'Running Side B…';
      try {
        const [a, b] = await Promise.all([
          runArenaSide(prompt, modelA, Number.isFinite(tempA) ? tempA : 0.2),
          runArenaSide(prompt, modelB, Number.isFinite(tempB) ? tempB : 0.8),
        ]);
        $('arenaMetaA').textContent = `${a.model} · ${a.tokens} tok · ${a.tok_s} tok/s · ${a.elapsed} ms`;
        $('arenaOutA').textContent = a.text;
        $('arenaMetaB').textContent = `${b.model} · ${b.tokens} tok · ${b.tok_s} tok/s · ${b.elapsed} ms`;
        $('arenaOutB').textContent = b.text;
      } catch (e) {
        toast(`Arena error: ${e.message || e}`);
      } finally {
        btn.disabled = false;
      }
    }

    async function buildCreateRecipe() {
      const raw = $('recipeRawText').value;
      const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      const examples = [];
      for (const line of lines) {
        const idx = line.indexOf('\t');
        if (idx > 0) {
          examples.push({
            user: line.slice(0, idx).trim(),
            assistant: line.slice(idx + 1).trim(),
          });
        }
      }
      if (!examples.length) {
        toast('Add at least one "user<TAB>assistant" line.');
        return;
      }
      const format = $('recipeFormatSel').value;
      const save_path = $('recipeSavePath').value.trim() || undefined;
      const res = await apiFetch('/api/studio/tune/recipe', {
        method: 'POST',
        body: { format, save_path, examples },
      });
      const data = await res.json();
      if (!res.ok) {
        toast(data.error?.message || 'Could not build recipe');
        return;
      }
      $('recipeOutputPre').textContent = data.jsonl || '';
      $('recipeMetaText').textContent = `${data.examples} examples · ${data.format}${data.saved_path ? ` · saved to ${data.saved_path}` : ''}`;
    }

    function initCreateListeners() {
      const seg = $('createTabSeg');
      if (!seg) return;
      seg.addEventListener('click', (e) => {
        const btn = e.target.closest('[data-create-tab]');
        if (btn) switchCreateTab(btn.dataset.createTab);
      });
      $('imgGenerateBtn')?.addEventListener('click', () => runCreateMedia('image'));
      $('vidGenerateBtn')?.addEventListener('click', () => runCreateMedia('video'));
      $('createGalleryGrid')?.addEventListener('click', async (e) => {
        const del = e.target.closest('[data-del-media]');
        if (!del) return;
        const name = del.dataset.delMedia;
        const res = await apiFetch(`/api/studio/media/file/${encodeURIComponent(name)}`, { method: 'DELETE' });
        if (res.ok) { toast(`Deleted ${name}`); refreshCreateGallery(); }
      });
      $('arenaRunBtn')?.addEventListener('click', runCreateArena);
      document.querySelectorAll('[data-arena-vote]').forEach((b) => {
        b.addEventListener('click', () => {
          const v = b.dataset.arenaVote;
          createState.arenaVotes[v] = (createState.arenaVotes[v] || 0) + 1;
          $('arenaScoreLabel').textContent = `Votes — A: ${createState.arenaVotes.A} · Tie: ${createState.arenaVotes.tie} · B: ${createState.arenaVotes.B}`;
        });
      });
      $('recipeBuildBtn')?.addEventListener('click', buildCreateRecipe);
    }
    initCreateListeners();
