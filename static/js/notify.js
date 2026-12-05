import { $, esc, hhmm, icon, qs } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { engine } from '/static/js/core.js';
// ============================================================================
// TOASTS — `notice` translated to what happened / what to do; never raw exceptions
// ============================================================================
// A5.1: notices live in the bell tray in the topbar — nothing floats over the stage.
// Sticky (A1): each stays until its X or Clear all. Repeats of the same notice fold into one
// row with a ×N count and move to the top. Unread count + worst level on the badge.
export const toasts = {
  list: [], MAX: 40, wired: false, unread: 0, worst: '',
  wire() {
    if (this.wired) return; this.wired = true;
    $('toast-clear').onclick = (e) => { e.stopPropagation(); this.clear(); };
    $('notif-btn').onclick = (e) => { e.stopPropagation(); this.open(!this.isOpen()); };
    $('notif-pop').addEventListener('click', (e) => e.stopPropagation());
    document.addEventListener('click', () => { if (this.isOpen()) this.open(false); });
  },
  isOpen() { return !$('notif-pop').hidden; },
  open(on) {
    this.wire();
    $('notif-pop').hidden = !on; $('notif-btn').setAttribute('aria-expanded', String(!!on));
    if (on) { this.unread = 0; this.worst = ''; }
    this.bar();
  },
  show(kind, title, body, { actions = [], detail = '' } = {}) {
    this.wire();
    const same = this.list.find((x) => x._rec.kind === kind && x._rec.title === title);
    let el = same;
    if (same) {
      same._rec.n++; same._rec.at = hhmm();
      const p = qs('p', same); if (p) p.textContent = body; else if (body) { const np = document.createElement('p'); np.textContent = body; qs('.x', same).after(np); }
      this.list = this.list.filter((x) => x !== same);
    } else {
      el = document.createElement('div');
      el.className = 'toast ' + kind; el.setAttribute('role', 'status');
      el.innerHTML = `<b>${esc(title)}<span class="cnt"></span><time></time></b><button class="icobtn x" aria-label="Dismiss">${icon('x', 'i')}</button>${body ? `<p>${esc(body)}</p>` : ''}${detail ? `<pre class="detail">${esc(detail)}</pre>` : ''}`;
      const acts = document.createElement('div'); acts.className = 'acts';
      for (const a of actions) { const b = document.createElement('button'); b.className = 'btn sm ' + (a.cls || ''); b.textContent = a.label; b.onclick = () => { a.run && a.run(el); if (!a.keep) this.dismiss(el); }; acts.appendChild(b); }
      if (detail) { const b = document.createElement('button'); b.className = 'btn sm ghost'; b.textContent = 'Show details'; b.onclick = () => { el.classList.toggle('detail-on'); b.textContent = el.classList.contains('detail-on') ? 'Hide details' : 'Show details'; }; acts.appendChild(b); }
      if (acts.children.length) el.appendChild(acts);
      qs('.x', el).onclick = () => this.dismiss(el);
      el._rec = { kind, title, body, at: hhmm(), n: 1 };
    }
    qs('.cnt', el).textContent = el._rec.n > 1 ? ` ×${el._rec.n}` : '';
    qs('time', el).textContent = el._rec.at;
    $('toasts').prepend(el); this.list.unshift(el);
    while (this.list.length > this.MAX) this.list.pop().remove();
    if (!this.isOpen()) {
      this.unread++;
      const rank = { err: 3, warn: 2, ok: 1, info: 1 };
      if ((rank[kind] || 0) > (rank[this.worst] || 0)) this.worst = kind;
      const btn = $('notif-btn'); btn.classList.remove('ping'); void btn.offsetWidth; btn.classList.add('ping');
    }
    this.bar();
    return el;
  },
  dismiss(el) { if (!el || !el.parentNode) return; this.list = this.list.filter((x) => x !== el); el.remove(); this.bar(); },
  clear() { for (const el of this.list) el.remove(); this.list = []; this.unread = 0; this.worst = ''; this.bar(); },
  bar() {
    const n = this.list.length, nb = $('notif-n');
    nb.hidden = !this.unread; nb.textContent = this.unread > 9 ? '9+' : String(this.unread);
    nb.className = 'nb ' + (this.worst || '');
    $('notif-btn').classList.toggle('has', n > 0);
    $('notif-btn').setAttribute('aria-label', `Notifications${this.unread ? ` — ${this.unread} new` : ''}`);
    $('toast-clear').hidden = !n; $('notif-empty').hidden = n > 0;
  },
};

export function translateNotice(m) {
  const text = String(m.text || '');
  const level = m.level === 'error' ? 'err' : m.level === 'warn' ? 'warn' : 'info';
  let title = text, body = '', detail = '', actions = [];
  const split = text.match(/^(.{6,70}?[.!?—])\s+(.+)$/s);
  if (split) { title = split[1].replace(/[—.]$/, ''); body = split[2]; }
  if (/^Turn failed:/i.test(text)) { title = 'That turn failed'; body = 'ORA couldn’t finish the reply. Try again; the cause is in the log.'; detail = text.replace(/^Turn failed:\s*/i, ''); }
  else if (/^Voice error:/i.test(text)) { title = 'The voice skipped a clause'; body = 'Playback continues with the next clause. Details are in the log.'; detail = text.replace(/^Voice error:\s*/i, ''); }
  else if (/^Voice engine failed to start:/i.test(text)) { title = 'The voice engine didn’t come back'; body = 'Replies stay on screen as text. Check the GPU and voice files, or switch engines in Tune › Voice.'; detail = text.split(':').slice(1).join(':').trim(); }
  else if (/^Speech recognition reload failed:/i.test(text)) { title = 'Speech recognition didn’t reload'; body = 'The previous model is still active. Pick another device or precision in Tune › Ears.'; detail = text.split(':').slice(1).join(':').trim(); }
  else if (/LM Studio isn.t answering/i.test(text)) { title = 'LM Studio isn’t answering'; body = 'Start the server in LM Studio and load a model. Ears and voice are fine; your question is kept.'; actions = [{ label: 'Retry now', cls: 'primary', run: () => engine.probe() }]; }
  else if (/^Still starting/i.test(text)) { title = 'Still starting'; body = text.replace(/^Still starting\s*/i, '').replace(/[()…]/g, '').trim(); }
  else if (/took too long/i.test(text)) { title = 'That reply took too long'; body = 'It was cancelled by the watchdog. Ask again, or raise Turn watchdog in Tune › Advanced.'; }
  else if (/crashed/i.test(text)) { title = 'The voice engine crashed'; body = 'Restarting it now. Replies stay on screen until it’s back.'; }
  else if (/^Sleeping\./i.test(text)) { title = 'Sleeping'; body = text.replace(/^Sleeping\.\s*/i, ''); }
  return { level, title, body, detail, actions };
}

// ============================================================================
// CONFIRM — in-page dialog, never window.confirm
// ============================================================================
export function confirmDialog(title, text, yesLabel = 'Delete') {
  return new Promise((resolve) => {
    const d = $('confirm'); $('confirm-title').textContent = title; $('confirm-text').textContent = text; $('confirm-yes').textContent = yesLabel;
    const done = (v) => { d.close(); resolve(v); };
    $('confirm-yes').onclick = () => done(true); $('confirm-no').onclick = () => done(false);
    d.oncancel = (e) => { e.preventDefault(); done(false); };
    d.showModal(); $('confirm-no').focus();
  });
}

// ============================================================================
// BANNERS — inline, persistent while the condition holds
// ============================================================================
export const banners = {
  show(id, kind, title, sub, actions = [], ico = 'circle-alert') {
    let el = $('banner-' + id);
    if (!el) { el = document.createElement('div'); el.id = 'banner-' + id; $('banners').appendChild(el); }
    el.className = 'banner ' + kind; el.setAttribute('role', kind === 'err' ? 'alert' : 'status');
    el.innerHTML = `${icon(ico, 'i')}<div class="txt">${esc(title)}${sub ? `<small>${esc(sub)}</small>` : ''}</div><div class="acts"></div>`;
    const acts = qs('.acts', el);
    for (const a of actions) { const b = document.createElement('button'); b.className = 'btn sm ' + (a.cls || ''); b.innerHTML = a.html || esc(a.label); b.onclick = () => a.run(b); acts.appendChild(b); }
  },
  hide(id) { const el = $('banner-' + id); if (el) el.remove(); },
  fromHealth(h) {
    if (h.llm && h.llm.ok === false) {
      const be = h.llm.backend || 'LM Studio', ol = be === 'Ollama';           // A18
      const url = (h.llm.url || (ol ? app.values.ollama_url : app.values.llm_base_url) || '').replace(/^https?:\/\//, '').replace(/\/v1\/?$/, '');
      this.show('llm', 'err', `${be} isn’t answering`, `nothing is listening${url ? ' at ' + url : ''} · ${ol ? (h.llm.error && /couldn|exited|didn't answer|switched off/.test(h.llm.error) ? h.llm.error : 'ORA is starting it') : 'start its server and load a model'}`,
        [{ label: 'Retry', cls: 'primary', run: (b) => { b.classList.add('busy'); engine.probe(); setTimeout(() => b.classList.remove('busy'), 1500); } }]);
    } else this.hide('llm');
    const t = h.tts || {};
    if (t.alive === false || (t.ready === false && (t.restarts || 0) > 0)) {
      this.show('tts', 'warn', t.alive === false ? 'The voice engine is down' : 'The voice engine is restarting', `replies show as text until it’s back${t.restarts ? ` · restart ${t.restarts} of 3` : ''}`,
        t.error ? [{ label: 'Show details', run: () => toasts.show('warn', 'Voice engine', '', { detail: t.error, ttl: 15000 }) }] : [], 'alert');
    } else this.hide('tts');
  },
};
export function copyText(text, btn) {
  const flash = (ok) => { if (!btn) return; const was = btn.innerHTML; btn.innerHTML = ok ? icon('check') : icon('x'); btn.classList.add('busy'); setTimeout(() => { btn.innerHTML = was; btn.classList.remove('busy'); }, 1200); };
  navigator.clipboard.writeText(text).then(() => flash(true), () => { flash(false); toasts.show('warn', 'Clipboard blocked', 'Chrome refused the copy. Click the page once and try again.'); });
}
