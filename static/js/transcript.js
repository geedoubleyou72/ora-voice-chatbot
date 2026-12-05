import { $, DEMO, capKeys, dateLabel, esc, hhmm, icon, qs, qsa, workHtml } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { claudeKey } from '/static/js/panes/claude.js';
import { copyText, toasts } from '/static/js/notify.js';
import { demo, engine } from '/static/js/core.js';
import { memoryPane } from '/static/js/panes/memory.js';
import { rail, transport } from '/static/js/transport.js';
import { topbar } from '/static/js/events.js';
// ============================================================================
// WORK MODE (A11) — voice parked, big model, text replies
// ============================================================================
export const workMode = {
  on: false, switching: false, model: '',
  update(m) {
    const was = this.on;
    this.on = !!m.on || m.phase === 'switching'; this.switching = m.phase === 'switching'; this.model = m.model || this.model;
    document.documentElement.toggleAttribute('data-work', this.on && !this.switching);
    this.button();
    if (!m.quiet) {
      if (m.phase === 'switching' && m.why === 'gave_up') transcript.sys('warn', 'Work model gave up', `${m.error || 'load failed'} · going back to voice`, 'info');
      else if (m.phase === 'switching') transcript.sys('info', m.on ? 'Switching to work mode' : 'Switching back to voice', m.on ? 'voice paused · loading the big model' : 'unloading the big model', 'info');
      else if (m.phase === 'on') transcript.sys('ok', 'Work mode', `${m.model || 'work model'} loaded in ${m.load_s} s · replies are text · say or type “voice mode” to switch back`, 'typed');
      else if (m.phase === 'off' && (was || m.load_s != null)) transcript.sys('ok', 'Voice mode', `live brain back in ${m.load_s} s`, 'voice');
      else if (m.phase === 'failed') transcript.sys('warn', 'Work mode didn’t start', m.error || '', 'info');
    }
    topbar();
  },
  // the switch in the composer row: on = work mode, disabled while models swap or offline
  button() {
    const b = $('work'); if (!b) return;
    const live = this.on && !this.switching;
    b.classList.toggle('on', live); b.setAttribute('aria-checked', live ? 'true' : 'false');
    b.disabled = this.switching || !app.connected;
    $('work-l').textContent = this.switching ? 'Switching…' : 'Work';
    b.title = live ? `Work mode on (${this.model || 'work model'}) — click or W to go back to voice` : 'Work mode: big local model, text replies, voice paused (W)';
  },
  toggle() { if (!this.switching && app.connected) engine.workMode(!this.on); },
};

export async function firstRunCheck(m) {
  const noHistory = !(m.history && m.history.length);
  const noMemory = !m.memory || (!m.memory.facts && !m.memory.personality && !m.memory.has_summary);
  let granted = false;
  try { if (navigator.permissions && navigator.permissions.query) granted = (await navigator.permissions.query({ name: 'microphone' })).state === 'granted'; } catch (e) {}
  if (DEMO && demo.micGranted != null) granted = demo.micGranted;
  app.firstRun = noHistory && noMemory && !granted;
  if (app.firstRun) { transcript.empty(); $('tsub').textContent = 'no conversations yet'; $('ttl').textContent = 'New conversation'; rail.refresh(); }
}

// ============================================================================
// TRANSCRIPT — ledger; cap 300 turns
// ============================================================================
export const transcript = {
  col: null, count: 0,
  init() { this.col = $('col'); },
  // A4 O5: one scroll per frame — reading scrollHeight after every token forced a layout per token
  scroll() {
    if (this._scrollRaf) return;
    this._scrollRaf = requestAnimationFrame(() => { this._scrollRaf = 0; const t = $('transcript'); if (t) t.scrollTop = t.scrollHeight; });
  },
  add(html) {
    if (!this.col) this.init();
    if (app.firstRun) { app.firstRun = false; this.col.innerHTML = ''; topbar(); }
    this.col.insertAdjacentHTML('beforeend', html);
    const el = this.col.lastElementChild;
    if (el.classList.contains('turn')) { this.count++; while (this.count > 300) { const first = qs('.turn', this.col); if (!first) break; first.remove(); this.count--; } }
    this.scroll(); return el;
  },
  divider(text) { return this.add(`<div class="divider caps">${esc(text)}</div>`); },
  clear() { if (!this.col) this.init(); this.col.innerHTML = ''; this.count = 0; app.ora = null; },
  user(source, text, time = hhmm()) {
    const who = source === 'voice' ? `${icon('voice')}voice` : source === 'typed' ? `${icon('typed')}typed` : 'you';
    app.turnCount++;
    return this.add(`<article class="turn turn-user ${source}"><div class="gut"><span class="who">${who}</span>${time ? `<time>${time}</time>` : ''}</div><div class="body">${esc(text)}</div></article>`);
  },
  oraTurn(id, time = hhmm(), streaming = true) {
    const el = this.add(`<article class="turn turn-ora ${streaming ? 'streaming' : ''}" data-turn="${id}"><div class="gut"><span class="who">ORA</span>${time ? `<time>${time}</time>` : ''}</div><div class="body"><p></p></div><div class="meta">${streaming ? '<span class="tag">live</span>' : ''}</div></article>`);
    return el;
  },
  token(m) {
    if (!app.ora || app.ora.dataset.turn !== String(m.turn)) app.ora = this.oraTurn(m.turn);
    // A4 O5: appendData on one Text node (textContent += rebuilt the whole reply on every token)
    const p = qs('p', app.ora);
    if (!p._tn || p._tn.parentNode !== p) { p._tn = document.createTextNode(p.textContent); p.textContent = ''; p.appendChild(p._tn); }
    p._tn.appendData(m.text);
    this.scroll();
  },
  reply(m) {
    let el = app.ora && app.ora.dataset.turn === String(m.turn) ? app.ora : qs(`.turn-ora[data-turn="${m.turn}"]`, this.col);
    if (!el) { if (!m.text) return; el = this.oraTurn(m.turn); }
    if (m.text && m.work) { el.classList.add('work'); qs('.body', el).innerHTML = workHtml(m.text); }
    else if (m.text) qs('p', el).textContent = m.text;
    el.classList.remove('streaming');
    if (!qs('.meta', el).textContent.trim() || qs('.meta .tag', el)) qs('.meta', el).innerHTML = '';
    app.ora = null;
  },
  thinking(m) {
    if (!app.ora || app.ora.dataset.turn !== String(m.turn)) app.ora = this.oraTurn(m.turn);
    qs('.meta', app.ora).innerHTML = `<span class="tag">thinking</span>`;
    this.scroll();
  },
  cancel(m) {
    const el = qs(`.turn-ora[data-turn="${m.turn}"]`, this.col) || (app.ora && app.ora.classList.contains('streaming') ? app.ora : null);
    if (el) { el.classList.remove('streaming'); el.classList.add('cut'); qs('.meta', el).innerHTML = '<span class="tag warn">interrupted</span>'; }
    app.ora = null;
  },
  metrics(m) {
    const el = qs(`.turn-ora[data-turn="${m.id}"]`, this.col);
    if (!el || m.first_audio_ms == null) return;
    const meta = qs('.meta', el); meta.textContent = (m.first_audio_ms / 1000).toFixed(2) + ' s'; meta.title = 'time to first word';
    meta.classList.toggle('slow', m.first_audio_ms > 1000);
    if (m.claude) claudeKey.badge(m.id, m.claude);
  },
  sys(kind, title, body, ico = 'info', action) {
    const el = this.add(`<article class="turn turn-sys ${kind === 'ok' ? '' : kind}"><div class="gut"></div><div class="body">${icon(ico)}<span>${esc(title)}${body ? ` — ${esc(body)}` : ''}</span>${action ? `<button class="lnk">${esc(action.label)}</button>` : ''}</div></article>`);
    if (action) qs('.lnk', el).onclick = () => { action.run(); qs('.lnk', el).remove(); };
    return el;
  },
  restore(history) {
    app.history = history;
    this.clear();
    if (!history.length) { this.divider(`Today · ${dateLabel()}`); return; }
    this.divider('Continued from last session');
    for (const h of history) {
      if (h.role === 'user') { this.user('', h.content, ''); app.turnCount--; }
      else { const el = this.oraTurn('h' + Math.random().toString(36).slice(2), '', false); qs('p', el).textContent = h.content; }
    }
    this.divider(`Today · ${dateLabel()}`);
  },
  forgot(m) {   // A10.4 voice "forget that": strike the exchange that just left memory
    const norm = (x) => String(x || '').replace(/\s+/g, ' ').trim();
    const u = norm(m.user), arts = qsa('#transcript .turn-user, #transcript .turn-ora').reverse();
    const hit = arts.find((a) => a.classList.contains('turn-user') && norm(qs('.body', a).textContent) === u);
    if (hit) {
      hit.classList.add('turn-forgotten');
      let n = hit.nextElementSibling; while (n && !n.classList.contains('turn-ora') && !n.classList.contains('turn-user')) n = n.nextElementSibling;
      if (n && n.classList.contains('turn-ora')) n.classList.add('turn-forgotten');
    }
    this.sys('ok', 'Forgotten', 'that exchange is gone from memory, its transcript and anything it saved to your profile', 'trash');
  },
  pastChat(m) {
    this.divider(`Past conversation · ${memoryPane.stamp(m.name)} · ${m.rows.length} turns`);
    for (const r of m.rows) {
      const u = this.user('', r.user, ''); u.classList.add('turn-past'); app.turnCount--;
      const o = this.oraTurn('p' + Math.random().toString(36).slice(2), '', false); o.classList.add('turn-past'); qs('p', o).textContent = r.assistant;
    }
    this.divider('End of past conversation');
  },
  empty() {
    if (!this.col) this.init();
    this.col.innerHTML = `<div class="empty">
      <div class="caps" style="margin-bottom:12px">First run · nothing remembered yet</div>
      <h1>ORA is ready. It can’t hear you yet.</h1>
      <p>Chrome asks for the microphone once. After that, ORA listens whenever the rail says so, and sleeps after ${app.values.hibernate_minutes || 20} minutes of quiet.</p>
      <button class="btn primary" id="empty-listen" style="height:36px; padding:0 16px">${icon('mic', 'i')}Listen</button>
      <span class="or">or type below and ORA will answer out loud</span>
      <div class="keys"><kbd class="k">Space</kbd><span>hold to talk</span><kbd class="k">L</kbd><span>listen on / off</span><kbd class="k">Esc</kbd><span>stop ORA mid-sentence</span><kbd class="k">?</kbd><span>every shortcut</span></div>
    </div>`;
    $('empty-listen').onclick = () => transport.toggleMic();
    this.count = 0;
  },
};

// ============================================================================
// IMAGE CARDS (A8) — progress → picture in the transcript; drop / paste to edit
// ============================================================================
export const IMG_STAGE = { queued: 'Getting ready', writing: 'Writing the prompt', handoff: 'Handing the GPU over', starting: 'Starting ComfyUI', painting: 'Painting', restoring: 'Getting my voice back' };

export const imageCards = {
  cards: {}, timer: null, active: null, wired: false, dragDepth: 0, pending: {},
  prune() {   // cards scrolled out of the 300-turn transcript are gone from the DOM — drop them
    const act = this.active && this.active.id;
    for (const k of Object.keys(this.cards)) if (k !== act && !(this.cards[k] && this.cards[k].isConnected)) delete this.cards[k];
    capKeys(this.pending, 16);
  },
  card(m) {
    let el = this.cards[m.id];
    if (el && el.isConnected) return el;
    const w = m.width || 1, h = m.height || 1, edit = m.kind === 'edit';
    const src = edit && m.source_id && this.cards[m.source_id] ? qs('img', this.cards[m.source_id]) : null;
    el = transcript.add(`<article class="turn turn-ora turn-img painting" data-img="${esc(m.id)}">
      <div class="gut"><span class="who">ORA</span><time>${hhmm()}</time></div>
      <div class="body">
        <div class="img-head">${icon('image')}<span class="img-req">${esc(edit ? 'Edit · ' : '')}${esc(m.request || '')}</span></div>
        <div class="img-frame" style="aspect-ratio:${w} / ${h}">${src ? `<img class="img-ghost" src="${esc(src.getAttribute('src'))}" alt="">` : ''}
          <div class="img-wait"><span class="img-stage">${esc(IMG_STAGE[m.stage] || 'Getting ready')}</span><div class="img-bar" role="progressbar" aria-label="Image progress" aria-valuemin="0" aria-valuemax="100"><i></i></div><span class="img-count mono"></span></div>
        </div>
        <div class="img-acts"><button class="btn sm" data-act="cancel">${icon('x', 'i')}Cancel</button><span class="img-note"></span></div>
      </div>
      <div class="meta"><span class="tag">painting</span></div>
    </article>`);
    qs('[data-act="cancel"]', el).onclick = (ev) => { ev.currentTarget.disabled = true; engine.imageCancel(); };
    this.cards[m.id] = el; this.prune(); return el;
  },
  progress(m) {
    const el = this.card(m); this.active = m;
    el._t0 = performance.now() - (m.since || 0) * 1000;
    const painting = m.stage === 'painting' && m.steps;
    const pct = m.stage === 'restoring' ? 100 : painting ? Math.round((m.step || 0) / m.steps * 100) : 0;
    qs('.img-stage', el).textContent = IMG_STAGE[m.stage] || m.stage;
    const bar = qs('.img-bar', el); bar.classList.toggle('indet', !painting && m.stage !== 'restoring'); qs('i', bar).style.width = pct + '%'; bar.setAttribute('aria-valuenow', String(pct));
    qs('.img-count', el).textContent = painting ? `${m.step || 0} / ${m.steps}` : '';
    qs('[data-act="cancel"]', el).hidden = m.stage === 'restoring';
    if (!this.timer) this.timer = setInterval(() => this.tick(), 500);
    this.tick(); rail.refresh();
  },
  tick() {
    const m = this.active; const el = m && this.cards[m.id];
    if (!el || !el.classList.contains('painting')) { clearInterval(this.timer); this.timer = null; return; }
    const s = (performance.now() - el._t0) / 1000;
    qs('.meta', el).innerHTML = `<span class="tag">painting</span><span class="img-secs">${s.toFixed(0)} s</span>`;
    if (app.state === 'painting') rail.setSub(this.railSub());
  },
  railSub() {
    const m = this.active; if (!m) return 'ComfyUI has the GPU';
    if (m.stage === 'painting' && m.steps) return `step ${m.step || 0} of ${m.steps} · say “stop” to cancel`;
    return `${(IMG_STAGE[m.stage] || 'working').toLowerCase()} · voice back when it’s done`;
  },
  finish(id) { const el = this.cards[id]; if (el) el.classList.remove('painting'); if (this.active && this.active.id === id) this.active = null; rail.refresh(); return el; },
  done(m) {
    const el = this.card(m); this.finish(m.id);
    const fr = qs('.img-frame', el); fr.style.aspectRatio = `${m.width || 1} / ${m.height || 1}`;
    fr.innerHTML = `<a href="${esc(m.url)}" target="_blank" rel="noopener" title="Open full size"><img src="${esc(m.url)}" alt="${esc(m.request || 'image')}" width="${m.width || ''}" height="${m.height || ''}"></a>`;
    const img = qs('img', fr); img.onload = () => { if (img.naturalWidth) fr.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`; transcript.scroll(); };
    const acts = qs('.img-acts', el);
    acts.innerHTML = `<a class="btn sm" href="${esc(m.url)}" target="_blank" rel="noopener">${icon('external', 'i')}Full size</a><button class="btn sm" data-act="reveal">${icon('folder', 'i')}Show in folder</button><button class="btn sm ghost" data-act="prompt" aria-expanded="false">${icon('eye', 'i')}Prompt</button><button class="btn sm ghost" data-act="copy">${icon('copy', 'i')}Copy prompt</button>`;
    const pr = document.createElement('p'); pr.className = 'img-prompt'; pr.hidden = true; pr.textContent = m.prompt || ''; qs('.body', el).appendChild(pr);
    qs('[data-act="reveal"]', acts).onclick = () => this.reveal(m.id);
    qs('[data-act="prompt"]', acts).onclick = (ev) => { pr.hidden = !pr.hidden; ev.currentTarget.setAttribute('aria-expanded', String(!pr.hidden)); };
    qs('[data-act="copy"]', acts).onclick = (ev) => copyText(m.prompt || '', ev.currentTarget);
    const size = m.width && m.height ? `${m.width}×${m.height}` : '';
    qs('.meta', el).innerHTML = `<span class="img-secs" title="request to picture">${m.seconds != null ? (+m.seconds).toFixed(1) + ' s' : ''}</span>${size ? `<small>${size}</small>` : ''}`;
    el.title = m.file || '';
    transcript.scroll();
  },
  failed(m) {
    const el = this.cards[m.id]; this.finish(m.id); if (!el) return;
    el.classList.add(m.cancelled ? 'stopped' : 'failed');
    qs('.img-wait', el).innerHTML = m.cancelled ? `<span class="img-stage">Stopped</span>` : `<span class="img-stage">${icon('circle-alert', 'i')}Couldn’t paint this</span><small class="img-err">${esc(m.error || '')}</small>`;
    qs('.img-acts', el).innerHTML = m.cancelled ? '' : `<button class="btn sm ghost" data-act="logs">${icon('folder', 'i')}Open logs</button>`;
    const lb = qs('[data-act="logs"]', el); if (lb) lb.onclick = () => fetch('/api/open_logs', { method: 'POST' }).catch(() => {});
    qs('.meta', el).innerHTML = `<span class="tag ${m.cancelled ? '' : 'err'}">${m.cancelled ? 'stopped' : 'failed'}</span>`;
  },
  source(m) {
    const el = transcript.add(`<article class="turn turn-user turn-drop" data-img="${esc(m.id)}"><div class="gut"><span class="who">${icon('image')}image</span><time>${hhmm()}</time></div><div class="body"><a href="${esc(m.url)}" target="_blank" rel="noopener"><img src="${esc(m.url)}" alt="${esc(m.name || 'dropped image')}"></a><span><b>${esc(m.name || 'Image')}</b><small>Ready to edit — say what to change, e.g. “make the sky purple”.</small></span></div></article>`);
    this.cards[m.id] = el;
  },
  // the finished picture moves into ORA's reply bubble ("Here it is."), under the text
  attach(m) {
    this.pending[m.turn] = m.id; capKeys(this.pending, 16); this.tryAttach(m.turn);
    setTimeout(() => {           // still not placed: tell the server log why
      if (!this.pending[m.turn]) { engine.log('info', `image ${m.id} placed in reply turn ${m.turn}`); return; }
      const card = this.cards[m.id], bubble = qs(`.turn-ora[data-turn="${m.turn}"]`, transcript.col);
      engine.log('error', `image ${m.id} not placed in turn ${m.turn}: card ${card ? card.className : 'missing'}, reply bubble ${bubble ? 'found' : 'missing'}`);
    }, 5000);
  },
  tryAttach(turn) {
    const id = this.pending[turn]; if (!id) return;
    const card = this.cards[id], bubble = qs(`.turn-ora[data-turn="${turn}"]`, transcript.col);
    if (!card || !bubble || !card.classList.contains('turn-img') || card.classList.contains('painting')) return;
    delete this.pending[turn];
    const box = document.createElement('div'); box.className = 'img-attached'; box.dataset.img = id;
    for (const sel of ['.img-frame', '.img-acts', '.img-prompt']) { const n = qs(sel, card); if (n) box.appendChild(n); }
    const cap = document.createElement('div'); cap.className = 'img-cap mono'; cap.textContent = [qs('.img-req', card)?.textContent, qs('.meta .img-secs', card)?.textContent, qs('.meta small', card)?.textContent].filter(Boolean).join(' · ');
    box.insertBefore(cap, box.children[1] || null);
    qs('.body', bubble).appendChild(box);
    card.remove(); this.cards[id] = bubble;
    transcript.scroll();
  },
  queued(m) { toasts.show('info', 'Painting — I’ll answer after', m.text ? `“${m.text}”` : ''); },
  async reveal(id) { try { const r = await fetch(`/api/image/${encodeURIComponent(id)}/reveal`, { method: 'POST' }); if (!r.ok) throw new Error((await r.json()).error); } catch (e) { toasts.show('warn', 'Couldn’t open the folder', String(e.message || e)); } },
  async upload(file) {
    if (!file || !/^image\//.test(file.type)) { toasts.show('warn', 'Not an image', 'Drop a PNG, JPEG, WebP, GIF or BMP.'); return; }
    if (DEMO) { this.source({ id: 'demo-drop', url: URL.createObjectURL(file), name: file.name }); return; }
    try {
      const r = await fetch('/api/image/upload', { method: 'POST', headers: { 'Content-Type': file.type, 'X-Filename': encodeURIComponent(file.name || 'pasted.png') }, body: file });
      const j = await r.json(); if (!r.ok || !j.ok) throw new Error(j.error || r.status);
    } catch (e) { toasts.show('err', 'Couldn’t take that image', String(e.message || e)); }
  },
  wire() {
    if (this.wired) return; this.wired = true;
    const dz = $('dropzone'), hasImg = (e) => Array.from((e.dataTransfer && e.dataTransfer.items) || []).some((i) => i.kind === 'file' && /^image\//.test(i.type));
    window.addEventListener('dragenter', (e) => { if (!hasImg(e)) return; e.preventDefault(); this.dragDepth++; dz.hidden = false; });
    window.addEventListener('dragover', (e) => { if (hasImg(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
    window.addEventListener('dragleave', () => { this.dragDepth = Math.max(0, this.dragDepth - 1); if (!this.dragDepth) dz.hidden = true; });
    window.addEventListener('drop', (e) => { if (!hasImg(e)) return; e.preventDefault(); this.dragDepth = 0; dz.hidden = true; const f = Array.from(e.dataTransfer.files).find((x) => /^image\//.test(x.type)); this.upload(f); });
    document.addEventListener('paste', (e) => { const f = Array.from((e.clipboardData && e.clipboardData.files) || []).find((x) => /^image\//.test(x.type)); if (f) { e.preventDefault(); this.upload(f); } });
  },
};
