import { $, esc, icon, params, qs, qsa, store } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { confirmDialog, toasts } from '/static/js/notify.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { transcript } from '/static/js/transcript.js';
import { put, skelCards, stateBlock, wire } from '/static/js/states.js';
// ============================================================================
// MEMORY PANE (A10.4) — Profile · Timeline · Search · Interview · Forget.
// One ws message type: engine.mem(op, args) → 'mem' {op, req, ok, ...}.
// ============================================================================
export const MEM_VIEWS = ['profile', 'timeline', 'search', 'interview', 'forget'];
export const memoryPane = {
  v: 'profile', req: 0, prof: null, tl: { items: [], total: 0 }, open_: new Set(), editing: null, searchReq: 0, lastQ: '', pv: null, stats_: null,
  init() {
    const want = params.get('mv') || store.get('ora.memView', 'profile');
    this.v = MEM_VIEWS.includes(want) ? want : 'profile';
    qsa('#mem-nav button').forEach((b) => b.onclick = () => this.view(b.dataset.v));
    $('mp-filter').addEventListener('input', () => this.renderProfile());
    $('mt-refresh').onclick = () => this.loadTimeline(true);
    $('mt-more').onclick = () => this.loadTimeline(false);
    let t = null;
    $('ms-q').addEventListener('input', () => { clearTimeout(t); t = setTimeout(() => this.search(), 220); });
    $('ms-form').onsubmit = (e) => { e.preventDefault(); clearTimeout(t); this.search(true); };
    $('mf-form').onsubmit = (e) => { e.preventDefault(); this.preview(); };
    $('mf-stats-refresh').onclick = () => this.ask('stats');
    $('pane-memory').addEventListener('keydown', (e) => {          // 1–5 switch views while focus is in the pane
      if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
      const n = '12345'.indexOf(e.key); if (n < 0) return;
      e.preventDefault(); const v = MEM_VIEWS[n]; this.view(v);
      (v === 'search' ? $('ms-q') : v === 'forget' ? $('mf-q') : qs(`#mem-nav [data-v="${v}"]`)).focus();
    });
    this.view(this.v, true);
  },
  ask(op, args = {}) { const req = ++this.req; engine.mem(op, { ...args, req }); return req; },
  view(v, quiet) {
    if (!MEM_VIEWS.includes(v)) return;
    this.v = v; store.set('ora.memView', v);
    qsa('#mem-nav button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v)));
    for (const n of MEM_VIEWS) $('mv-' + n).hidden = n !== v;
    if (!quiet && dock.tab === 'memory') this.load();
    this.sub();
  },
  open() { this.load(); },
  load() {
    if (this.v === 'profile') { if (!this.prof) this.skel('mp-secs', true); this.ask('profile'); }
    else if (this.v === 'timeline') this.loadTimeline(true);
    else if (this.v === 'search') { $('ms-q').focus(); if (this.lastQ) this.search(true); else this.searchEmpty(); }
    else if (this.v === 'forget') { this.ask('stats'); }
    else if (this.v === 'interview') engine.send({ type: 'interview_status' });
    this.ask('stats');
  },
  skel(id, groups) {
    const li = '<li class="skel"><div class="sk"></div></li><li class="skel"><div class="sk" style="width:55%"></div></li><li class="skel"><div class="sk" style="width:70%"></div></li>';
    $(id).innerHTML = groups ? `<div class="sk-stack">${skelCards(3)}</div>` : li;
  },
  sub(text) {
    if (dock.tab !== 'memory') return;
    if (text) { $('dock-sub').textContent = text; return; }
    const st = this.stats_;
    $('dock-sub').textContent = st ? `${st.profile} profile line${st.profile === 1 ? '' : 's'}${st.archive ? ` · ${st.sessions} conversation${st.sessions === 1 ? '' : 's'}` : ''}` : 'memory/';
  },
  counts(m) { if (m && this.stats_) { this.stats_.profile = (m.facts || 0) + (m.personality || 0); this.sub(); } },
  fail(m, retry) {
    toasts.show('err', m.op === 'search' ? 'Search failed' : 'Memory change failed', m.error || 'Something went wrong — details are in the log.');
    if (retry) retry();
  },
  // ---------------------------------------------------------------- ws in
  on(m) {
    if (m.op === 'changed') { if (dock.tab === 'memory') this.load(); else this.prof = null; return; }
    if (m.op === 'forget_preview' && m.req == null) { this.pv = m; if (m.ok) $('mf-q').value = m.about; this.renderPreview(); return; }   // asked by voice
    if (m.op === 'stats') { if (m.ok !== false) { this.stats_ = m; this.renderStats(); this.sub(); this.state(); } return; }
    if (m.op === 'profile') { if (m.ok) { this.prof = m; this.renderProfile(); } else $('mp-secs').innerHTML = this.errBox(m.error, 'mp-retry'), $('mp-retry').onclick = () => this.load(); return; }
    if (m.op === 'profile_op') { if (!m.ok) this.fail(m); else if (!m.unchanged) toasts.show('ok', { add: 'Added to your profile', edit: 'Profile line updated', delete: 'Removed from your profile' }[this.lastOp] || 'Profile updated', m.text); this.editing = null; this.ask('profile'); return; }
    if (m.op === 'timeline') { this.renderTimeline(m); return; }
    if (m.op === 'episode_edit') { if (!m.ok) this.fail(m); else toasts.show('ok', 'Summary saved', 'ORA uses your wording from now on.'); this.editing = null; this.loadTimeline(true); return; }
    if (m.op === 'search') { if (m.req !== this.searchReq) return; this.renderSearch(m); return; }
    if (m.op === 'forget_preview') { this.pv = m; this.renderPreview(); return; }
    if (m.op === 'profile_forget_text') { if (!m.ok) this.fail(m); else toasts.show('ok', 'Undone', `“${m.text}” is out of your profile.`); this.prof = null; if (dock.tab === 'memory') this.load(); return; }
    if (m.op === 'forget_about' || m.op === 'forget_turns' || m.op === 'forget_session') {
      if (!m.ok) return this.fail(m);
      const what = m.op === 'forget_session' ? 'Conversation deleted' : 'Forgotten';
      const bits = [];
      if (m.turns) bits.push(`${m.turns} exchange${m.turns === 1 ? '' : 's'}`);
      if (m.profile && m.profile.length) bits.push(`${m.profile.length} profile line${m.profile.length === 1 ? '' : 's'}`);
      if (m.episodes) bits.push(`${m.episodes} summar${m.episodes === 1 ? 'y' : 'ies'} rebuilt later`);
      toasts.show('ok', what, bits.join(' · ') || (m.op === 'forget_session' ? 'Its exchanges and summary are gone too.' : 'Nothing matched.'));
      if (m.op === 'forget_about') { this.pv = null; $('mf-out').innerHTML = ''; $('mf-q').value = ''; }
      this.prof = null; this.load();
    }
  },
  errBox(msg, id) {
    const ro = /locked|read-only|permission|denied/i.test(msg || '');
    setTimeout(() => wire({ [id + '-sys']: () => dock.switch('system') }), 0);
    return stateBlock({ kind: 'err', title: ro ? 'Memory is read-only right now' : 'Memory didn’t answer',
      why: ro ? 'Recall and new profile lines are paused; chatting still works and today’s turns are kept in the transcript file. Another ORA window may still be running — close it, then retry.'
        : 'Chatting still works. The log has the details.',
      cause: msg || 'no answer from the memory store', acts: [{ id, label: 'Retry', icon: 'refresh', primary: true, retry: true, kbd: 'R' }, { id: id + '-sys', label: 'Open System', ghost: true, kbd: 'S' }] });
  },
  // D2 §7 Memory loading: episodes being built from past conversations (stats.pending / summarizable, polled while visible)
  poll: null,
  state() {
    const s = this.stats_, box = $('mem-state'); if (!box || !s) return;
    clearTimeout(this.poll); this.poll = null;
    let html = '';
    if (s.archive === false) {
      html = stateBlock({ kind: 'err', title: 'Memory archive isn’t open', why: 'Timeline and search fall back to the transcript files; your profile still works.', cause: 'see “archive:” in logs/app.log',
        acts: [{ id: 'ms-st-retry', label: 'Retry', icon: 'refresh', primary: true, retry: true, kbd: 'R' }, { id: 'ms-st-sys', label: 'Open System', ghost: true, kbd: 'S' }] });
    } else if (s.pending > 0 && s.worker) {
      const total = Math.max(s.summarizable || 0, s.pending), done = Math.max(0, total - s.pending), w = s.worker;
      html = stateBlock({ kind: 'loading', title: 'Building memory from your conversations', count: `${done} / ${total}`, prog: total ? done / total * 100 : 0,
        why: w.lm_down ? `Waiting for ${w.server || 'the brain'} — it picks up again on its own` : w.paused ? 'Paused while you talk — resumes when you’re quiet' : 'Local model · one conversation at a time · pauses whenever you talk' });
      if (dock.tab === 'memory') this.poll = setTimeout(() => this.ask('stats'), 10000);
    }
    put(box, html);
    wire({ 'ms-st-retry': () => this.ask('stats'), 'ms-st-sys': () => dock.switch('system') });
  },
  // ---------------------------------------------------------------- profile
  renderProfile() {
    const m = this.prof; if (!m) return;
    const f = $('mp-filter').value.trim().toLowerCase();
    let shown = 0;
    const html = m.sections.map((s) => {
      const lines = s.lines.filter((l) => !f || l.text.toLowerCase().includes(f) || s.name.toLowerCase().includes(f));
      shown += lines.length;
      if (f && !lines.length) return '';
      const adding = this.editing && this.editing.add && this.editing.section === s.name;
      const rows = lines.map((l) => {
        const ed = this.editing && !this.editing.add && this.editing.section === s.name && this.editing.i === l.i;
        if (ed) return `<li class="mp-edit"><form class="mp-form" data-s="${esc(s.name)}" data-i="${l.i}"><input class="inp" value="${esc(l.text)}" aria-label="Edit line"><div class="btnrow tight"><button class="btn sm primary" type="submit">Save</button><button class="btn sm ghost" type="button" data-cancel>Cancel</button></div></form></li>`;
        return `<li data-s="${esc(s.name)}" data-i="${l.i}"><div><span class="mp-t">${esc(l.text)}</span><time>${esc([l.date, l.source].filter(Boolean).join(' · '))}</time></div><div class="acts"><button data-act="edit" title="Edit" aria-label="Edit: ${esc(l.text.slice(0, 60))}">${icon('pencil')}</button><button class="del" data-act="delete" title="Forget this line" aria-label="Forget: ${esc(l.text.slice(0, 60))}">${icon('trash')}</button></div></li>`;
      }).join('');
      const add = adding ? `<li class="mp-edit"><form class="mp-form" data-s="${esc(s.name)}" data-add="1"><input class="inp" placeholder="New line under ${esc(s.name)}" aria-label="New line under ${esc(s.name)}"><div class="btnrow tight"><button class="btn sm primary" type="submit">Add</button><button class="btn sm ghost" type="button" data-cancel>Cancel</button></div></form></li>` : '';
      const box = rows || add ? `<div class="group"><ul class="mlist mp-list">${rows}${add}</ul></div>` : (s.measured && m.count ? '<p class="mp-none">Measured from your conversations once there are about 30 exchanges.</p>' : '');
      return `<div class="sect${box ? '' : ' mp-empty'}"><div class="sect-h"><span class="caps">${esc(s.name)} · ${s.lines.length}${s.core ? '<i class="mp-core" title="Always in ORA’s prompt">core</i>' : ''}</span><button class="lnk" data-add="${esc(s.name)}" aria-label="Add a line under ${esc(s.name)}">${icon('plus')}Add</button></div>${box}</div>`;
    }).join('');
    if (!m.count && !f && !this.editing) {           // D2 §7 Memory empty: one block, two ways in
      $('mp-secs').innerHTML = stateBlock({ title: 'ORA doesn’t know you yet', why: 'A one-time spoken interview fills your profile — about 45–60 minutes, voice-led, typing works too. Say “skip”, “go back” or “let’s continue later” any time.',
        acts: [{ id: 'mp-iv', label: 'Start the interview', icon: 'mic', primary: true }, { id: 'mp-add1', label: 'Add a line myself', icon: 'plus', ghost: true }] });
      $('mp-iv').onclick = () => { this.view('interview'); engine.send({ type: 'interview_start' }); };
      $('mp-add1').onclick = () => { this.editing = { add: true, section: (m.sections[0] || {}).name || 'Basics' }; this.renderProfile(); };
      $('mp-count').textContent = '0 lines';
      return;
    }
    $('mp-secs').innerHTML = html || stateBlock({ title: `No line matches “${f}”`, why: 'The filter looks at every line and section name.', acts: [{ id: 'mp-clear', label: 'Clear filter', icon: 'x' }] });
    if ($('mp-clear')) $('mp-clear').onclick = () => { $('mp-filter').value = ''; this.renderProfile(); $('mp-filter').focus(); };
    const first = qs('#mp-secs .sect'); if (first) first.classList.add('first');
    $('mp-count').textContent = f ? `${shown} of ${m.count}` : `${m.count} lines`;
    qsa('#mp-secs [data-add]').forEach((b) => { if (b.tagName === 'BUTTON') b.onclick = () => { this.editing = { add: true, section: b.dataset.add }; this.renderProfile(); }; });
    qsa('#mp-secs li[data-i] [data-act]').forEach((b) => b.onclick = async () => {
      const li = b.closest('li'), sec = li.dataset.s, i = +li.dataset.i;
      const line = m.sections.find((x) => x.name === sec).lines.find((x) => x.i === i);
      if (b.dataset.act === 'edit') { this.editing = { section: sec, i }; this.renderProfile(); return; }
      if (await confirmDialog('Forget this line?', `“${line.text}” is removed from profile.md and ORA stops using it.`, 'Forget')) { this.lastOp = 'delete'; this.ask('profile_op', { action: 'delete', section: sec, index: i, expect: line.text }); }
    });
    qsa('#mp-secs .mp-form').forEach((fm) => {
      const inp = qs('input', fm); inp.focus(); if (!fm.dataset.add) inp.select();
      const cancel = () => { this.editing = null; this.renderProfile(); };
      qs('[data-cancel]', fm).onclick = cancel;
      inp.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); cancel(); } });
      fm.onsubmit = (e) => {
        e.preventDefault(); const text = inp.value.trim(); if (!text) { inp.focus(); return; }
        qs('button[type=submit]', fm).classList.add('busy');
        if (fm.dataset.add) { this.lastOp = 'add'; this.ask('profile_op', { action: 'add', section: fm.dataset.s, text }); }
        else { const sec = fm.dataset.s, i = +fm.dataset.i, line = m.sections.find((x) => x.name === sec).lines.find((x) => x.i === i); this.lastOp = 'edit'; this.ask('profile_op', { action: 'edit', section: sec, index: i, expect: line.text, text }); }
      };
    });
  },
  // ---------------------------------------------------------------- timeline
  loadTimeline(reset) {
    if (reset) { this.tl = { items: [], total: 0 }; if (!$('mt-list').children.length) this.skel('mt-list'); }
    this.ask('timeline', { offset: reset ? 0 : this.tl.items.length, limit: 30 });
  },
  when(iso) { if (!iso) return ''; const d = new Date(iso); if (isNaN(d)) return iso.slice(0, 16).replace('T', ' '); const today = new Date(); const y = new Date(today); y.setDate(today.getDate() - 1); const hm = iso.slice(11, 16); if (d.toDateString() === today.toDateString()) return `today ${hm}`; if (d.toDateString() === y.toDateString()) return `yesterday ${hm}`; return `${d.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })} ${hm}`; },
  renderTimeline(m) {
    const bare = (on) => $('mt-list').parentElement.classList.toggle('bare', on);
    if (!m.ok) { bare(true); $('mt-list').innerHTML = `<li class="st-li">${this.errBox(m.error, 'mt-retry')}</li>`; $('mt-retry').onclick = () => this.loadTimeline(true); return; }
    this.tl.items = m.offset ? this.tl.items.concat(m.items) : m.items; this.tl.total = m.total; this.tl.archive = m.archive;
    const items = this.tl.items;
    $('mt-h').textContent = `Conversations · ${m.total}`;
    $('mt-more').hidden = items.length >= m.total;
    bare(!items.length);
    if (!items.length) { $('mt-list').innerHTML = `<li class="st-li">${stateBlock({ title: 'No conversations yet', why: 'Everything you say to ORA lands here, with a summary written while it’s idle.' })}</li>`; return; }
    $('mt-list').innerHTML = items.map((c) => {
      const open = this.open_.has(c.id), ed = this.editing && this.editing.ep === c.episode_id && c.episode_id != null;
      const title = c.title || (c.current ? 'This conversation' : (m.archive ? 'Not summarised yet' : memoryPane.stamp(c.id)));
      const chips = (c.topics || []).map((t) => `<span class="chip">${esc(t)}</span>`).join('');
      const list = (h, xs) => xs && xs.length ? `<div class="mt-k">${h}</div><ul class="mt-ul">${xs.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : '';
      const detail = !open ? '' : ed
        ? `<form class="mt-form" data-ep="${c.episode_id}"><input class="inp" name="title" value="${esc(c.title)}" aria-label="Summary title"><textarea class="txt" name="summary" rows="5" aria-label="Summary text">${esc(c.summary)}</textarea><div class="btnrow tight"><button class="btn sm primary" type="submit">Save summary</button><button class="btn sm ghost" type="button" data-cancel>Cancel</button></div></form>`
        : `<div class="mt-detail">${c.summary ? `<p>${esc(c.summary)}</p>` : `<p class="mt-none">${c.current ? 'ORA summarises this conversation after it ends.' : m.archive ? 'ORA writes a summary the next time it’s idle.' : 'Summaries need the memory database.'}</p>`}${chips ? `<div class="chips">${chips}</div>` : ''}${list('Decided', c.decisions)}${list('Left open', c.open_threads)}
           <div class="btnrow tight"><button class="btn sm" data-view="${esc(c.id)}">${icon('eye')}View transcript</button>${c.episode_id != null ? `<button class="btn sm ghost" data-edit="${c.episode_id}">${icon('pencil')}Edit summary</button>` : ''}${c.current ? '' : `<button class="btn sm ghost danger" data-del="${esc(c.id)}">${icon('trash')}Forget</button>`}</div></div>`;
      return `<li class="mt-row${c.current ? ' cur' : ''}${open ? ' open' : ''}"><div><button class="mt-head" data-id="${esc(c.id)}" aria-expanded="${open}"><span class="name">${esc(title)}</span><span class="sub">${esc(this.when(c.started))} · ${c.turns} turn${c.turns === 1 ? '' : 's'}</span></button>${detail}</div><div class="acts mt-acts">${icon('chevron-right', 'i s mt-chev')}</div></li>`;
    }).join('');
    qsa('#mt-list .mt-head').forEach((b) => b.onclick = () => { const id = b.dataset.id; this.open_.has(id) ? this.open_.delete(id) : this.open_.add(id); this.renderTimeline({ ...m, ok: true, offset: 0, items: this.tl.items }); });
    qsa('#mt-list [data-view]').forEach((b) => b.onclick = () => engine.memoryChat(b.dataset.view + '.jsonl'));
    qsa('#mt-list [data-edit]').forEach((b) => b.onclick = () => { this.editing = { ep: +b.dataset.edit }; this.renderTimeline({ ...m, ok: true, offset: 0, items: this.tl.items }); });
    qsa('#mt-list [data-del]').forEach((b) => b.onclick = async () => { if (await confirmDialog('Forget this conversation?', `Everything from ${this.when(this.tl.items.find((x) => x.id === b.dataset.del).started)} goes — the transcript, every exchange in the archive and its summary. Profile lines stay; delete those under Profile.`, 'Forget')) this.ask('forget_session', { session: b.dataset.del }); });
    qsa('#mt-list .mt-form').forEach((fm) => {
      const cancel = () => { this.editing = null; this.renderTimeline({ ...m, ok: true, offset: 0, items: this.tl.items }); };
      qs('[data-cancel]', fm).onclick = cancel;
      fm.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); cancel(); } });
      fm.onsubmit = (e) => { e.preventDefault(); qs('button[type=submit]', fm).classList.add('busy'); this.ask('episode_edit', { episode_id: +fm.dataset.ep, title: fm.title.value, summary: fm.summary.value }); };
      fm.title.focus();
    });
  },
  // ---------------------------------------------------------------- search
  searchEmpty() { $('ms-meta').textContent = ''; $('ms-out').innerHTML = '<div class="state"><h4>Search everything ORA remembers</h4><p>A name, a place, a topic — your profile, every conversation summary and every exchange since the first one.</p></div>'; },
  search(force) {
    const q = $('ms-q').value.trim();
    if (!q) { this.lastQ = ''; this.searchEmpty(); return; }
    if (q === this.lastQ && !force) return;
    this.lastQ = q; $('ms-meta').textContent = 'searching…';
    this.searchReq = this.ask('search', { q });
  },
  mark(text, words) {
    let h = esc(text);
    for (const w of words) { if (w.length < 2) continue; h = h.replace(new RegExp(`\\b(${w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\w*)`, 'gi'), '<mark>$1</mark>'); }
    return h;
  },
  renderSearch(m) {
    if (m.hint) { $('ms-meta').textContent = ''; $('ms-out').innerHTML = `<div class="mempty boxed">${esc(m.hint)}</div>`; return; }
    if (m.ok === false) { $('ms-meta').textContent = ''; $('ms-out').innerHTML = this.errBox(m.error, 'ms-retry'); $('ms-retry').onclick = () => this.search(true); return; }
    const words = m.q.toLowerCase().split(/[^\p{L}\p{N}']+/u).filter((w) => w.length > 1);
    const n = m.profile.length + m.episodes.length + m.turns.length;
    $('ms-meta').textContent = `${n} · ${m.ms} ms${m.semantic ? ' · +meaning' : ''}`;
    if (!n) { $('ms-out').innerHTML = stateBlock({ title: `Nothing about “${m.q}”`, why: 'Not in your profile, a summary or any exchange.', cause: m.error || '' }); return; }
    const sect = (h, n2, body) => n2 ? `<div class="sect"><div class="sect-h"><span class="caps">${h} · ${n2}</span></div><div class="group"><ul class="mlist">${body}</ul></div></div>` : '';
    const prof = m.profile.map((p) => `<li data-s="${esc(p.section)}" data-i="${p.i}"><div><span>${this.mark(p.text, words)}</span><time>${esc(p.section)} · ${esc([p.date, p.source].filter(Boolean).join(' · '))}</time></div><div class="acts"><button class="del" data-pdel title="Forget this line" aria-label="Forget: ${esc(p.text.slice(0, 60))}">${icon('trash')}</button></div></li>`).join('');
    const eps = m.episodes.map((e) => `<li><div><span class="name">${this.mark(e.title, words)}</span><time>${esc(e.date)}</time><p class="ms-sum">${this.mark(e.summary, words)}</p></div><div class="acts"><button data-view="${esc(e.session)}" title="View transcript" aria-label="View conversation ${esc(e.title)}">${icon('eye')}</button></div></li>`).join('');
    const turns = m.turns.map((t) => `<li data-t="${t.id}"><div><time>${esc(this.when(t.ts))}${t.route && t.route !== 'local' ? ` · ${esc(t.route)}` : ''}${t.source === 'interview' ? ' · interview' : ''}</time><p class="ms-x"><b>You</b>${this.mark(t.user, words)}</p><p class="ms-x"><b>ORA</b>${this.mark(t.assistant, words)}</p></div><div class="acts"><button class="del" data-tdel title="Forget this exchange" aria-label="Forget this exchange">${icon('trash')}</button></div></li>`).join('');
    $('ms-out').innerHTML = sect('Profile', m.profile.length, prof) + sect('Conversations', m.episodes.length, eps) + sect('Exchanges', m.turns.length, turns) + (m.error ? `<div class="mem-err">${icon('circle-alert')}<span>${esc(m.error)}</span></div>` : '');
    const first = qs('#ms-out .sect'); if (first) first.classList.add('first');
    qsa('#ms-out [data-view]').forEach((b) => b.onclick = () => engine.memoryChat(b.dataset.view + '.jsonl'));
    qsa('#ms-out [data-tdel]').forEach((b) => b.onclick = async () => {
      const id = +b.closest('li').dataset.t, t = m.turns.find((x) => x.id === id);
      if (await confirmDialog('Forget this exchange?', `“${t.user.slice(0, 140)}” — gone from the archive, its transcript, and any profile line it taught ORA.`, 'Forget')) { this.ask('forget_turns', { ids: [id] }); b.closest('li').classList.add('gone'); }
    });
    qsa('#ms-out [data-pdel]').forEach((b) => b.onclick = async () => {
      const li = b.closest('li'), p = m.profile.find((x) => x.section === li.dataset.s && x.i === +li.dataset.i);
      if (await confirmDialog('Forget this line?', `“${p.text}” is removed from profile.md and ORA stops using it.`, 'Forget')) { this.lastOp = 'delete'; this.ask('profile_op', { action: 'delete', section: p.section, index: p.i, expect: p.text }); li.classList.add('gone'); }
    });
  },
  // ---------------------------------------------------------------- forget
  preview() {
    const about = $('mf-q').value.trim(); if (!about) { $('mf-q').focus(); return; }
    $('mf-find').classList.add('busy'); $('mf-out').innerHTML = '<p class="mf-wait">Looking through everything…</p>';
    this.ask('forget_preview', { about });
  },
  renderPreview() {
    $('mf-find').classList.remove('busy');
    const m = this.pv; if (!m) { $('mf-out').innerHTML = ''; return; }
    if (!m.ok) { $('mf-out').innerHTML = `<div class="mem-err">${icon('circle-alert')}<span>${esc(m.error)}</span></div>`; return; }
    if (!m.total) { $('mf-out').innerHTML = `<p class="mf-wait">Nothing about “${esc(m.about)}” — there’s nothing to forget.</p>`; return; }
    const cnt = (k, one, many) => k ? `<div><b class="mono">${k}</b>${k === 1 ? one : many}</div>` : '';
    const sample = (m.sample || []).map((t) => `<li><time>${esc(this.when(t.ts))}</time><span><b>You</b> ${esc(t.user.slice(0, 160))}</span></li>`).join('');
    const prof = (m.profile || []).map((p) => `<li><span><b>Profile</b> ${esc(p)}</span></li>`).join('');
    $('mf-out').innerHTML = `<div class="mf-counts">${cnt(m.turns, 'exchange', 'exchanges')}${cnt(m.sessions, 'conversation', 'conversations')}${cnt(m.episodes, 'summary', 'summaries')}${cnt((m.profile || []).length, 'profile line', 'profile lines')}</div>
      <ul class="mf-sample">${prof}${sample}</ul>${m.turns > (m.sample || []).length ? `<p class="mf-more">…and ${m.turns - (m.sample || []).length} more exchange${m.turns - (m.sample || []).length === 1 ? '' : 's'}.</p>` : ''}
      <div class="btnrow tight"><button class="btn sm danger" id="mf-go">${icon('trash')}Forget all of it</button><button class="btn sm ghost" id="mf-cancel">Cancel</button></div>
      <p class="mf-note">Matches need every word of “${esc(m.words.join(' '))}” close together. Summaries that mention it are rewritten from what’s left.</p>`;
    $('mf-cancel').onclick = () => { this.pv = null; $('mf-out').innerHTML = ''; $('mf-q').focus(); };
    $('mf-go').onclick = async () => {
      if (await confirmDialog(`Forget everything about ${m.about}?`, 'This can’t be undone. The exchanges leave the archive and their transcripts; matching profile lines are removed; affected summaries are rebuilt.', 'Forget it all')) {
        $('mf-go').classList.add('busy'); this.ask('forget_about', { about: m.about });
      }
    };
  },
  renderStats() {
    const s = this.stats_; if (!s) return;
    const row = (k, v) => `<div><div class="k">${k}</div><div class="v"><span class="mono">${esc(String(v))}</span></div></div>`;
    $('mf-stats').innerHTML = s.archive
      ? row('Conversations', s.sessions) + row('Exchanges', s.turns) + row('Summaries', s.episodes) + row('Profile lines', s.profile) + row('Forgotten', `${s.forgotten} item${s.forgotten === 1 ? '' : 's'}`) + row('Search', s.semantic ? 'keyword + meaning' : 'keyword (meaning loads in the background)') + row('Span', s.first ? `${s.first.slice(0, 10)} → ${(s.last || '').slice(0, 10)}` : '—')
      : row('Archive', 'not open — see “archive:” in the log') + row('Profile lines', s.profile);
  },
  // ---------------------------------------------------------------- compat
  stamp(name) { const m = String(name || '').match(/(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/); return m ? `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}` : String(name || '').replace(/^chat-/, '').replace(/\.jsonl$/, ''); },
  render(m) { if (m.ok === false) toasts.show('err', 'Memory change failed', 'profile.md couldn’t be written — details are in the log.'); this.prof = null; if (dock.tab === 'memory') this.load(); },
  saved(m) {
    app.memory = m; this.counts(m);
    const kind = m.saved; if (!kind) return;
    const idx = (kind === 'personality' ? m.personality : m.facts) - 1;
    transcript.sys('ok', kind === 'personality' ? 'Personality updated' : 'Remembered', '', 'bookmark', { label: 'Undo', run: () => (m.text ? engine.mem('profile_forget_text', { text: m.text }) : engine.memoryDelete({ kind, index: idx })) });
    this.prof = null; if (dock.tab === 'memory') this.load();
  },
};

// ============================================================================
// INTERVIEW (A10.2b) — Memory tab block + the chip under ORA's state on the stage
// ============================================================================
export const interviewUI = {
  st: null,
  init() {
    $('iv-go').onclick = () => engine.send({ type: 'interview_start' });
    $('iv-pause').onclick = () => engine.send({ type: 'interview_pause' });
    $('iv-end').onclick = async () => {
      if (await confirmDialog('End the interview for good?', 'ORA stops asking. Everything you already answered stays in memory/profile.md, and you can redo any part from here.', 'End it')) engine.send({ type: 'interview_end' });
    };
  },
  due() { const s = this.st; return !!(s && s.available && !s.completed && (s.state === 'new' || s.state === 'paused')); },
  update(m) {
    if (!m) return;
    this.st = m; app.interview = m;
    $('iv-sect').hidden = !m.available; $('iv-off').hidden = !!m.available;
    if (m.available) {
      const pct = m.total ? Math.round(m.done / m.total * 100) : 0;
      $('iv-bar').style.width = pct + '%'; $('iv-prog').setAttribute('aria-valuenow', String(pct));
      const label = { new: 'not started', running: 'in progress', paused: 'paused', done: 'complete' }[m.state] || m.state;
      $('iv-sub').textContent = `${m.done} of ${m.total} · ${label}`;
      const c = m.current;
      $('iv-now').textContent = m.state === 'done'
        ? `Done — ${m.answered} answered, ${m.skipped} skipped. Redo any part below.`
        : c ? `${m.state === 'running' ? 'Now' : 'Next'}: ${c.title} · ${c.n} of ${c.of} — “${c.question}”` : '';
      $('iv-go').textContent = m.state === 'new' ? 'Start interview' : 'Resume';
      $('iv-go').hidden = m.state === 'running' || m.state === 'done';
      $('iv-pause').hidden = m.state !== 'running';
      $('iv-end').hidden = m.state === 'done' || m.completed;
      const curSec = c && m.state === 'running' ? c.section : null;
      $('iv-secs').innerHTML = (m.sections || []).map((s) => `<li class="${s.id === curSec ? 'cur' : ''}"><div><span class="name">${esc(s.title)}</span><span class="sub"> · ${s.done}/${s.total}${s.distilling ? ' · writing to profile…' : s.distilled ? ' · in profile' : ''}</span></div><div class="acts">${s.done && s.id !== curSec ? `<button class="iv-redo" data-redo="${esc(s.id)}" title="Ask this part again">Redo</button>` : ''}</div></li>`).join('');
      qsa('#iv-secs [data-redo]').forEach((b) => b.onclick = async () => {
        if (await confirmDialog('Redo this part?', 'ORA asks these questions again now. Your old answers stay in the archive; this part’s interview lines in profile.md are replaced when you finish it.', 'Redo')) engine.send({ type: 'interview_redo', section: b.dataset.redo });
      });
    }
    this.chip();
  },
  chip() {
    const el = $('sh-iv'); if (!el) return;
    const m = this.st, on = !!(m && m.available && m.state === 'running' && m.current);
    el.hidden = !on; if (!on) return;
    el.innerHTML = `<b>Interview</b>${esc(m.current.title)} · ${m.current.n}/${m.current.of}<span class="mono">${m.done} of ${m.total}</span>`;
  },
};
