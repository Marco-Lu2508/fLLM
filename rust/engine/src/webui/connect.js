// ==========================================================================
    // Settings > Connect other apps, second card: "Connect a coding tool".
    // The text comes from the server (GET /api/studio/connect), which builds it with the same code as
    // `fllm-rs connect TOOL`, so the page and the command always agree. Nothing is written from here: the card
    // shows the environment lines and the config files with a copy button each.
    // ==========================================================================

    (function connectCodingTool() {
      const pane = document.getElementById('spane-claude-code');
      if (!pane) return;

      const card = document.createElement('div');
      card.className = 'app-card';
      card.style.marginTop = '12px';
      card.innerHTML =
        '<div class="app-card-title" data-ct-static="title">' + tr("Connect a coding tool") + '</div>' +
        '<p class="app-item-desc" style="margin-bottom:10px;" data-ct-static="intro">' + tr("Pick your tool: you get the exact settings for this server and the model that is loaded now. The same text comes from {0} in a terminal, which can also write the files for you ({1}).", '<span class="mono">' + tr("fllm-rs connect TOOL") + '</span>', '<span class="mono">' + tr("--write") + '</span>') + '</p>' +
        '<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:10px;">' +
        '  <select class="ui-select" id="ctTool" style="width:auto;"></select>' +
        '  <select class="ui-select" id="ctShell" style="width:auto;"><option value="powershell">' + tr("PowerShell") + '</option><option value="sh">' + tr("bash / zsh") + '</option><option value="cmd">' + tr("cmd") + '</option></select>' +
        '</div>' +
        '<div id="ctOut"></div>' +
        '<div class="app-item-desc mono" id="ctStatus" style="margin-top:8px;font-size:11px;"></div>';
      pane.appendChild(card);

      const out = card.querySelector('#ctOut');
      const status = card.querySelector('#ctStatus');
      const toolSelect = card.querySelector('#ctTool');
      const shellSelect = card.querySelector('#ctShell');
      shellSelect.value = /Win/i.test(navigator.platform || '') ? 'powershell' : 'sh';
      let loaded = null;

      function block(title, text) {
        const wrap = document.createElement('div');
        wrap.className = 'code-card';
        wrap.style.margin = '8px 0 0';
        const head = document.createElement('div');
        head.className = 'code-card-header';
        const label = document.createElement('span');
        label.textContent = title;
        const copy = document.createElement('button');
        copy.className = 'btn btn-xs btn-ghost';
        copy.textContent = tr("Copy");
        copy.addEventListener('click', async () => {
          try { await navigator.clipboard.writeText(text); copy.textContent = tr("Copied"); } catch (e) { copy.textContent = tr("Copy failed"); }
          setTimeout(() => { copy.textContent = tr("Copy"); }, 1500);
        });
        head.appendChild(label);
        head.appendChild(copy);
        const pre = document.createElement('pre');
        pre.textContent = text;
        wrap.appendChild(head);
        wrap.appendChild(pre);
        return wrap;
      }

      function render() {
        out.textContent = '';
        if (!loaded) return;
        (loaded.notes || []).forEach((note) => {
          const p = document.createElement('div');
          p.className = 'app-item-desc';
          p.style.margin = '4px 0';
          p.textContent = tr(note);
          out.appendChild(p);
        });
        const env = (loaded.env && loaded.env[shellSelect.value]) || [];
        if (env.length) out.appendChild(block(tr("Environment"), env.join('\n')));
        (loaded.files || []).forEach((file) => {
          out.appendChild(block(file.path + (file.problem ? tr(" (cannot be created here)") : ''), file.content || file.problem));
        });
        if (loaded.snippet) out.appendChild(block(loaded.snippet.title, loaded.snippet.text));
        if ((loaded.start || []).length) out.appendChild(block(tr("Start"), loaded.start.join('\n')));
        const hasKey = typeof state !== 'undefined' && state && state.apiKeyRequired;
        status.textContent = hasKey ? tr("The key \"fllm\" is a placeholder; this server wants a real key, put yours in its place.") : tr("The key \"fllm\" is a placeholder: this server accepts any value.");
      }

      async function load() {
        try {
          const res = await apiFetch('/api/studio/connect?tool=' + encodeURIComponent(toolSelect.value || 'claude-code'));
          loaded = await res.json();
          if (!toolSelect.options.length && Array.isArray(loaded.tools)) {
            loaded.tools.forEach((t) => {
              const o = document.createElement('option');
              o.value = t.id;
              o.textContent = t.id + ' - ' + tr(t.what);
              toolSelect.appendChild(o);
            });
            toolSelect.value = 'claude-code';
          }
          render();
        } catch (e) {
          status.textContent = tr("Could not read the settings: {0}", ((e && e.message) || e));
        }
      }

      toolSelect.addEventListener('change', load);
      shellSelect.addEventListener('change', render);
      // built before a saved language's catalogue arrives: refresh the static texts on a switch
      window.__fllmRebuildQueue = window.__fllmRebuildQueue || [];
      window.__fllmRebuildQueue.push(() => {
        card.querySelector('[data-ct-static="title"]').textContent = tr('Connect a coding tool');
        card.querySelector('[data-ct-static="intro"]').innerHTML = tr('Pick your tool: you get the exact settings for this server and the model that is loaded now. The same text comes from {0} in a terminal, which can also write the files for you ({1}).', '<span class="mono">' + tr('fllm-rs connect TOOL') + '</span>', '<span class="mono">' + tr('--write') + '</span>');
        load();
      });
      // the card is built when the pane is first shown, so the page start does not wait for it
      const nav = document.querySelector('#settingsMenuNav [data-spane="claude-code"]');
      let started = false;
      const start = () => { if (!started) { started = true; load(); } };
      if (nav) nav.addEventListener('click', start);
      if (pane.classList.contains('active')) start();
    })();
