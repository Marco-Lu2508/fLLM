    // ==========================================================================
    // "Desktop app" section of the settings. Only inside the desktop app (the Tauri window injects
    // __TAURI_INTERNALS__); in a normal browser this file does nothing.
    // ==========================================================================
    (function desktopSettings() {
      const tauri = window.__TAURI_INTERNALS__;
      if (!tauri || typeof tauri.invoke !== 'function') return;
      const nav = document.getElementById('settingsMenuNav');
      const content = document.querySelector('.settings-content-scroll');
      if (!nav || !content) return;
      const call = (cmd, args) => tauri.invoke(cmd, args || {});

      // A link to another site opens in the default browser; the window stays on the Studio (it has no address bar to come back with).
      document.addEventListener('click', (e) => {
        const a = e.target.closest && e.target.closest('a[href]');
        if (!a) return;
        let u;
        try { u = new URL(a.getAttribute('href'), location.href); } catch { return; }
        if (['http:', 'https:', 'mailto:'].includes(u.protocol) && u.origin !== location.origin) {
          e.preventDefault();
          call('open_external', { url: u.href }).catch(() => {});
        }
      }, true);

      const item = (title, desc, actions) =>
        `<div class="app-card-item"><div class="app-item-info"><div class="app-item-title">${title}</div>` +
        `<div class="app-item-desc">${desc}</div></div><div class="app-item-actions">${actions}</div></div>`;
      const toggle = (id) => `<label class="ui-switch"><input type="checkbox" id="${id}"><span class="ui-switch-track"></span></label>`;

      const button = document.createElement('button');
      button.className = 'settings-nav-btn';
      button.dataset.spane = 'desktop';
      button.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><rect width="20" height="14" x="2" y="3" rx="2"/><path d="M8 21h8"/><path d="M12 17v4"/></svg><span>' + tr('Desktop app') + '</span>';
      nav.insertBefore(button, nav.firstElementChild ? nav.children[1] : null);

      const pane = document.createElement('div');
      pane.className = 'settings-pane';
      pane.id = 'spane-desktop';
      pane.innerHTML =
        '<div class="app-card"><div class="app-card-title">' + tr('Desktop app') + '</div>' +
        item(tr('Keep running in the tray'), tr('Closing the window hides it instead of quitting. Quit from the tray icon.'), toggle('chkDesktopTray')) +
        item(tr('Start fLLM when I sign in'), tr('Starts the app when you sign in to this computer.'), toggle('chkDesktopAutostart')) +
        item(tr('Quick entry hotkey'), tr('Works from any program: brings fLLM to the front with a new chat. Click the field and press the keys; it needs Ctrl, Alt or Cmd. It does not work on some Linux desktops (Wayland).'),
          '<input type="text" readonly class="ui-input mono" id="inpQuickEntry" style="width:170px;" placeholder="' + tr('Off') + '"> <button class="btn btn-sm btn-ghost" id="btnQuickEntryClear">' + tr('Off') + '</button> <button class="btn btn-sm btn-ghost" id="btnQuickEntryDefault">' + tr('Default') + '</button>') +
        item(tr('Graphics backends'), '<span id="desktopVariantDesc">' + tr('Which build of the server runs. Automatic picks the best one for this computer. Takes effect when the server restarts.') + '</span>',
          '<select class="ui-input" id="selDesktopVariant" style="width:230px;"></select>') +
        item(tr('Server log'), '<span class="mono" id="desktopLogFolder"></span>', '<button class="btn btn-sm btn-secondary" id="btnDesktopLogs">' + tr('Open log folder') + '</button>') +
        item(tr('Server'), tr('Stops the server and starts it again. The page reloads when it is ready.'), '<button class="btn btn-sm btn-secondary" id="btnDesktopRestart">' + tr('Restart server') + '</button>') +
        '<div class="app-card-item"><div class="app-item-desc" id="desktopStatus"></div></div></div>';
      content.appendChild(pane);

      const status = (text) => { pane.querySelector('#desktopStatus').textContent = text || ''; };
      const fail = (e) => status(String((e && e.message) || e));
      const refresh = () => call('get_desktop_settings').then((s) => {
        pane.querySelector('#chkDesktopTray').checked = !!s.keepInTray;
        pane.querySelector('#chkDesktopAutostart').checked = !!s.autostart;
        pane.querySelector('#desktopLogFolder').textContent = s.logFolder;
        pane.querySelector('#inpQuickEntry').value = s.quickEntry || '';
        defaultQuickEntry = s.defaultQuickEntry || '';
        const vs = s.variants || [];
        const sel = pane.querySelector('#selDesktopVariant');
        sel.innerHTML = '<option value="auto">' + tr('Automatic') + '</option>' + vs.map((v) =>
          `<option value="${v.name}"${v.installed ? '' : ' disabled'}>${v.label}${v.installed ? '' : ' (' + tr('not installed') + ')'}</option>`).join('');
        sel.value = s.variant || 'auto';
        sel.disabled = vs.filter((v) => v.installed).length < 2;
        const env = s.variantFromEnv ? tr(' The environment variable FLLM_DESKTOP_VARIANT={0} overrides this choice.', s.variantFromEnv) : '';
        const running = s.activeVariantLabel ? tr(' Running now: {0}.', s.activeVariantLabel) : '';
        pane.querySelector('#desktopVariantDesc').textContent =
          (vs.length && sel.disabled ? tr('This installation holds one server build only.') : tr('Which build of the server runs. Automatic picks the best one for this computer. Takes effect when the server restarts.')) + running + env;
        // the hardware card of the settings names the variant too
        const choice = document.getElementById('hwChoiceText');
        if (choice) {
          let line = document.getElementById('hwDesktopVariant');
          if (!line) {
            line = document.createElement('div');
            line.id = 'hwDesktopVariant';
            line.className = 'app-item-desc';
            choice.insertAdjacentElement('afterend', line);
          }
          line.textContent = s.activeVariantLabel ? tr('Server build: {0}.{1}', s.activeVariantLabel, s.variantNote ? ' ' + s.variantNote : '') : '';
        }
      }).catch(fail);
      pane.querySelector('#selDesktopVariant').addEventListener('change', (e) => {
        call('set_variant', { value: e.target.value }).then(() => status(tr('Restart the server to use the new choice.'))).catch((err) => { fail(err); refresh(); });
      });
      // quick entry: the field records a key combination in the form the app understands ("Ctrl+Alt+Space")
      let defaultQuickEntry = '';
      const setQuickEntry = (value) => call('set_quick_entry', { value }).then(() => { status(''); return refresh(); }).catch((e) => { fail(e); refresh(); });
      const hotkeyText = (e) => {
        if (['Control', 'Shift', 'Alt', 'Meta'].includes(e.key)) return '';
        let key = e.key;
        if (/^Key[A-Z]$/.test(e.code || '')) key = e.code.slice(3);
        else if (/^Digit[0-9]$/.test(e.code || '')) key = e.code.slice(5);
        else if (key === ' ') key = 'Space';
        else if (key.length === 1) key = key.toUpperCase();
        const mods = [e.ctrlKey && 'Ctrl', e.altKey && 'Alt', e.shiftKey && 'Shift', e.metaKey && 'Super'].filter(Boolean);
        if (!e.ctrlKey && !e.altKey && !e.metaKey) { status(tr('Use at least one of Ctrl, Alt or Cmd.')); return ''; }
        return [...mods, key].join('+');
      };
      pane.querySelector('#inpQuickEntry').addEventListener('keydown', (e) => {
        if (e.key === 'Tab') return;
        e.preventDefault();
        e.stopPropagation();
        const text = hotkeyText(e);
        if (text) setQuickEntry(text);
      });
      pane.querySelector('#btnQuickEntryClear').addEventListener('click', () => setQuickEntry(''));
      pane.querySelector('#btnQuickEntryDefault').addEventListener('click', () => setQuickEntry(defaultQuickEntry));

      pane.querySelector('#chkDesktopTray').addEventListener('change', (e) => {
        call('set_keep_in_tray', { value: e.target.checked }).then(() => status('')).catch(fail);
      });
      pane.querySelector('#chkDesktopAutostart').addEventListener('change', (e) => {
        call('set_autostart', { value: e.target.checked }).then(() => status('')).catch((err) => { fail(err); refresh(); });
      });
      pane.querySelector('#btnDesktopLogs').addEventListener('click', () => call('open_log_folder').catch(fail));
      pane.querySelector('#btnDesktopRestart').addEventListener('click', () => call('restart_server').catch(fail));
      button.addEventListener('click', refresh);
      refresh();
    })();

