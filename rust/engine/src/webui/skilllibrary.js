// ==========================================================================
    // Skills that come with the app, and importing one from a URL.
    //  - The library ships inside the binary; installing writes a normal skill file the user can edit.
    //  - Import takes any http(s) address that serves a SKILL.md (for example a raw GitHub link).
    // ==========================================================================

    function build_skillLibrary() {
      const pane = document.getElementById('spane-skills');
      if (!pane) return;

      const card = document.createElement('div');
      card.className = 'app-card sk-card';
      card.style.marginTop = '12px';
      card.innerHTML =
        '<div class="app-card-title">' + tr("Skills that come with the app") + '</div>' +
        '<div class="app-item-desc" style="margin-bottom:8px;">' + tr("One click writes them into your skills folder — as a normal file you can change afterwards.") + '</div>' +
        '<div id="skLibList"><div class="app-item-desc">' + tr("Loading ...") + '</div></div>' +
        '<div style="display:flex;gap:6px;align-items:center;margin-top:12px;flex-wrap:wrap;">' +
        '  <input class="ui-input mono" id="skImportUrl" placeholder="https://raw.githubusercontent.com/you/repo/main/SKILL.md" style="flex:1;min-width:260px;" autocomplete="off">' +
        '  <button class="btn btn-sm" id="btnSkillImport">' + tr("Import from URL") + '</button>' +
        '</div>' +
        '<div class="app-item-desc mono" id="skLibStatus" style="margin-top:8px;font-size:11px;white-space:pre-wrap;"></div>';
      pane.appendChild(card);

      // Skills from the open directory (skills.sh) and any other GitHub repository: type owner/repo, pick, install.
      const finder = document.createElement('div');
      finder.className = 'app-card sk-card';
      finder.style.marginTop = '12px';
      finder.innerHTML =
        '<div class="app-card-title">' + tr("Find skills on GitHub") + '</div>' +
        '<div class="app-item-desc" style="margin-bottom:8px;">' + tr("Skills are folders with a SKILL.md in a GitHub repository, for example {0} or {1}.", '<span class="mono">' + tr("anthropics/skills") + '</span>', '<span class="mono">' + tr("vercel-labs/skills") + '</span>') + ' ' +
        tr("Type the repository (or paste the command of a skills directory) to see what it offers. A skill is a text file that tells the assistant how to do something: read it before you install it.") + ' ' +
        '<a href="#" id="skFindWeb">' + tr("Browse the directory at skills.sh") + '</a></div>' +
        '<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">' +
        '  <input class="ui-input mono" id="skRepo" placeholder="' + 'owner/repo' + '" style="flex:1;min-width:220px;" autocomplete="off">' +
        '  <button class="btn btn-sm" id="skRepoGo">' + tr("Show skills") + '</button>' +
        '</div>' +
        '<div id="skRepoList" style="margin-top:8px;"></div>' +
        '<details id="skDir" style="margin-top:12px;"><summary class="app-item-desc" style="cursor:pointer;">' + tr("Search the skills.sh directory from here (needs a Vercel token)") + '</summary>' +
        '<div class="app-item-desc" style="margin:8px 0;">' + tr("skills.sh lets you search and see the most installed skills when you send a token of a Vercel project with OIDC Federation turned on ({0} writes it as VERCEL_OIDC_TOKEN). The token is saved on this computer only, never shown again, and expires after about 12 hours. Without it, the GitHub search above does the same job for a repository you name.", '<span class="mono">' + tr("vercel env pull") + '</span>') + '</div>' +
        '<div style="display:flex;gap:6px;flex-wrap:wrap;"><input class="ui-input mono" id="skTok" type="password" placeholder="' + tr("Vercel token") + '" style="flex:1;min-width:220px;" autocomplete="new-password"><button class="btn btn-sm" id="skTokSave">' + tr("Save token") + '</button><button class="btn btn-sm btn-ghost" id="skTokClear">' + tr("Remove it") + '</button></div>' +
        '<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;"><input class="ui-input" id="skDirQ" placeholder="' + tr("Search skills (empty: the most installed)") + '" style="flex:1;min-width:220px;" autocomplete="off"><select id="skDirView" class="ui-select"><option value="all-time">' + tr("Most installed") + '</option><option value="trending">' + tr("Trending") + '</option><option value="hot">' + tr("Hot") + '</option></select><button class="btn btn-sm" id="skDirGo">' + tr("Search") + '</button></div>' +
        '<div id="skDirList" style="margin-top:8px;"></div></details>' +
        '<div class="app-item-desc mono" id="skRepoStatus" style="margin-top:8px;font-size:11px;white-space:pre-wrap;"></div>';
      pane.appendChild(finder);
      const fsay = (text) => { finder.querySelector('#skRepoStatus').textContent = text || ''; };
      const flist = finder.querySelector('#skRepoList');

      finder.querySelector('#skFindWeb').addEventListener('click', async (e) => {
        e.preventDefault();
        const r = await apiFetch('/api/studio/open-url', { method: 'POST', body: { url: 'https://www.skills.sh/' } });
        if (!r.ok) toast((await r.json().catch(() => ({}))).error?.message || tr('Could not open URL.'));
      });

      async function showRepo() {
        const repo = finder.querySelector('#skRepo').value.trim();
        if (!repo) { fsay(tr("Type a repository like owner/repo.")); return; }
        fsay(tr("Looking ..."));
        flist.innerHTML = '';
        try {
          const res = await apiFetch('/api/studio/skills/github?repo=' + encodeURIComponent(repo));
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { fsay((data.error && data.error.message) || tr('Could not read the repository.')); return; }
          const skills = data.skills || [];
          fsay(skills.length ? trPlural('{0} skill{1} in {2}', skills.length, data.repo, data.truncated ? tr(' (the list is cut off)') : '') : tr('{0} has no SKILL.md files.', data.repo));
          flist.innerHTML = skills.map((k) =>
            '<div style="display:flex;gap:8px;align-items:flex-start;border-bottom:1px solid var(--border);padding:6px 0;">' +
            '  <div style="flex:1;"><div class="app-item-title" style="font-size:12px;">' + escapeHtml(k.name) + '</div>' +
            '    <div class="app-item-desc">' + escapeHtml(k.description || k.path) + '</div></div>' +
            '  <button class="btn btn-xs ' + (k.installed ? 'btn-ghost' : 'btn-secondary') + '" data-gh-install="' + escapeHtml(k.url) + '" data-gh-name="' + escapeHtml(k.name) + '"' + (k.installed ? ' disabled' : '') + '>' + (k.installed ? tr('installed') : tr('Install')) + '</button>' +
            '</div>').join('');
        } catch (err) {
          fsay(tr("Could not read the repository: {0}", ((err && err.message) || err)));
        }
      }
      const dsay = fsay;
      const dlist = finder.querySelector('#skDirList');
      async function searchDirectory() {
        dsay(tr("Searching ..."));
        dlist.innerHTML = '';
        try {
          const q = finder.querySelector('#skDirQ').value.trim();
          const view = finder.querySelector('#skDirView').value;
          const res = await apiFetch('/api/studio/skills/directory?q=' + encodeURIComponent(q) + '&view=' + encodeURIComponent(view));
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { dsay((data.error && data.error.message) || tr('The directory did not answer.')); return; }
          if (!data.configured) { dsay(tr("Save a Vercel token first.")); return; }
          const skills = data.skills || [];
          dsay(skills.length ? tr('{0} skills from skills.sh.', skills.length) : tr('Nothing found.'));
          dlist.innerHTML = skills.map((k) =>
            '<div style="display:flex;gap:8px;align-items:flex-start;border-bottom:1px solid var(--border);padding:6px 0;">' +
            '  <div style="flex:1;"><div class="app-item-title" style="font-size:12px;">' + escapeHtml(k.name) + '</div>' +
            '    <div class="app-item-desc">' + escapeHtml(k.id) + (k.installs ? ' · ' + escapeHtml(tr('{0} installs', uiFormatNumber(Number(k.installs)))) : '') + '</div></div>' +
            '  <button class="btn btn-xs ' + (k.installed ? 'btn-ghost' : 'btn-secondary') + '" data-dir-install="' + escapeHtml(k.id) + '"' + (k.installed ? ' disabled' : '') + '>' + (k.installed ? tr('installed') : tr('Install')) + '</button>' +
            '</div>').join('');
        } catch (err) {
          dsay(tr("The directory did not answer: {0}", ((err && err.message) || err)));
        }
      }
      finder.querySelector('#skDirGo').addEventListener('click', searchDirectory);
      finder.querySelector('#skDirQ').addEventListener('keydown', (e) => { if (e.key === 'Enter') searchDirectory(); });
      async function saveToken(token) {
        const res = await apiFetch('/api/studio/skills/directory/token', { method: 'POST', body: { token } });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) { dsay((data.error && data.error.message) || tr('Could not save it.')); return; }
        finder.querySelector('#skTok').value = '';
        dsay(token ? tr('Token saved.') : tr('Token removed.'));
        if (token) searchDirectory();
      }
      finder.querySelector('#skTokSave').addEventListener('click', () => { const t = finder.querySelector('#skTok').value.trim(); if (t) saveToken(t); });
      finder.querySelector('#skTokClear').addEventListener('click', () => saveToken(''));
      dlist.addEventListener('click', async (e) => {
        const btn = e.target.closest('[data-dir-install]');
        if (!btn || btn.disabled) return;
        dsay(tr("Installing ..."));
        try {
          const res = await apiFetch('/api/studio/skills/directory/install', { method: 'POST', body: { id: btn.dataset.dirInstall } });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { dsay((data.error && data.error.message) || tr('Could not install it.')); return; }
          btn.textContent = tr("installed");
          btn.disabled = true;
          const audits = (data.audits || []).map((a) => `${a.provider}: ${a.status}${a.risk ? ' (' + a.risk + ')' : ''}`).join(', ');
          dsay(audits ? tr('Installed {0} with audits. It is in your skills folder and can be edited there.', data.name) + ' ' + tr('Security audits: {0}', audits) + '.' : tr('Installed {0}. It is in your skills folder and can be edited there.', data.name));
          await load();
          if (typeof window.fllmSkillsReload === 'function') window.fllmSkillsReload();
        } catch (err) {
          dsay(tr("Could not install it: {0}", ((err && err.message) || err)));
        }
      });

      finder.querySelector('#skRepoGo').addEventListener('click', showRepo);
      finder.querySelector('#skRepo').addEventListener('keydown', (e) => { if (e.key === 'Enter') showRepo(); });
      flist.addEventListener('click', async (e) => {
        const btn = e.target.closest('[data-gh-install]');
        if (!btn || btn.disabled) return;
        fsay(tr('Installing {0} ...', btn.dataset.ghName));
        try {
          const res = await apiFetch('/api/studio/skills/import', { method: 'POST', body: { url: btn.dataset.ghInstall, name: btn.dataset.ghName } });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { fsay((data.error && data.error.message) || tr('Could not install it.')); return; }
          btn.textContent = tr("installed");
          btn.disabled = true;
          fsay(tr('Installed {0}. It is in your skills folder now and can be edited there. Extra files of the skill (scripts, references) are not copied.', data.name));
          await load();
          if (typeof window.fllmSkillsReload === 'function') window.fllmSkillsReload();
        } catch (err) {
          fsay(tr("Could not install it: {0}", ((err && err.message) || err)));
        }
      });

      const list = card.querySelector('#skLibList');
      const say = (text) => { card.querySelector('#skLibStatus').textContent = text || ''; };

      async function load() {
        try {
          const res = await apiFetch('/api/studio/skills/library');
          const data = await res.json();
          const skills = data.skills || [];
          list.innerHTML = skills.map((s) =>
            '<div style="display:flex;gap:8px;align-items:flex-start;border-bottom:1px solid var(--border);padding:6px 0;" data-lib="' + escapeHtml(s.name) + '">' +
            '  <div style="flex:1;">' +
            '    <div class="app-item-title" style="font-size:12px;">' + escapeHtml(s.name) + '</div>' +
            '    <div class="app-item-desc">' + escapeHtml(tr(s.description)) + '</div>' +
            '    <div class="app-item-desc" style="font-size:11px;opacity:.75;">' + escapeHtml(tr('when: {0}', s.when)) + '</div>' +
            '  </div>' +
            '  <button class="btn btn-xs ' + (s.installed ? 'btn-ghost' : 'btn-secondary') + '" data-lib-install="' + escapeHtml(s.name) + '"' + (s.installed ? ' disabled' : '') + '>' +
            (s.installed ? tr('installed') : tr('Install')) + '</button>' +
            '</div>').join('');
          if (!skills.length) list.innerHTML = '<div class="app-item-desc">' + tr("The library is empty.") + '</div>';
        } catch (e) {
          list.innerHTML = '<div class="app-item-desc">' + escapeHtml(tr('Could not read the library: {0}', (e && e.message) || String(e))) + '</div>';
        }
      }

      list.addEventListener('click', async (e) => {
        const btn = e.target.closest('[data-lib-install]');
        if (!btn || btn.disabled) return;
        const name = btn.dataset.libInstall;
        say(tr('Installing {0} ...', name));
        try {
          const res = await apiFetch('/api/studio/skills/library', { method: 'POST', body: { name } });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { say((data.error && data.error.message) || tr('Could not install it.')); return; }
          say(tr('Installed {0}. It is in your skills folder now and can be edited there.', name));
          await load();
          if (typeof window.fllmSkillsReload === 'function') window.fllmSkillsReload();
        } catch (err) {
          say(tr("Could not install it: {0}", ((err && err.message) || err)));
        }
      });

      card.querySelector('#btnSkillImport').addEventListener('click', async () => {
        const url = card.querySelector('#skImportUrl').value.trim();
        if (!url) { say(tr("Give the address of a SKILL.md.")); return; }
        say(tr("Fetching ..."));
        try {
          const res = await apiFetch('/api/studio/skills/import', { method: 'POST', body: { url } });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { say((data.error && data.error.message) || tr('Could not import it.')); return; }
          card.querySelector('#skImportUrl').value = '';
          say(tr('Imported {0} ({1} bytes).', data.name, uiFormatNumber(Number(data.bytes || 0))));
          await load();
          if (typeof window.fllmSkillsReload === 'function') window.fllmSkillsReload();
        } catch (err) {
          say(tr("Could not import it: {0}", ((err && err.message) || err)));
        }
      });

      load();
    }
function rebuild_skillLibrary() {
  document.querySelectorAll('.sk-card').forEach((e) => e.remove());
  build_skillLibrary();
}
window.__fllmRebuildQueue = window.__fllmRebuildQueue || [];
window.__fllmRebuildQueue.push(rebuild_skillLibrary);
build_skillLibrary();

