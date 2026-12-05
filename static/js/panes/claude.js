import { $, capKeys, icon, qs } from '/static/js/util.js';
import { confirmDialog } from '/static/js/notify.js';
import { engine } from '/static/js/core.js';
import { rail } from '/static/js/transport.js';
import { transcript } from '/static/js/transcript.js';
// ============================================================================
// CLAUDE (A7) — the key row in Tune › Brain (write-only: the key goes to
// Windows Credential Manager and never comes back), month spend, and a
// "Claude" tag + cost on turns that were handed to Claude.
// ============================================================================

export const claudeKey = {
  st: null, verify: null, turns: {},
  row() {
    const r = document.createElement('div'); r.className = 'row cl-row'; r.id = 'cl-row';
    r.innerHTML = `<div class="lab"><b>Claude API key</b><small id="cl-sub">checking…</small></div>`
      + `<div class="ctl span2 cl-acts"><input class="inp" id="cl-key" type="password" autocomplete="off" spellcheck="false" placeholder="sk-ant-… · Enter saves" aria-label="Anthropic API key">`
      + `<button class="btn sm primary" id="cl-save">Save</button><button class="btn sm ghost" id="cl-test" title="Check the saved key">Test</button>`
      + `<button class="btn sm ghost" id="cl-clear" title="Remove the saved key" aria-label="Remove the saved key">${icon('trash')}</button></div><span></span>`;
    const inp = qs('#cl-key', r);
    const save = () => { const k = inp.value.trim(); if (!k) { inp.focus(); return; } engine.claudeKeySet(k); inp.value = ''; this.sub('checking the key…'); };
    qs('#cl-save', r).onclick = save;
    inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); save(); } });
    qs('#cl-test', r).onclick = () => { engine.claudeStatus(true); this.sub('checking the key…'); };
    qs('#cl-clear', r).onclick = async () => { if (await confirmDialog('Remove the Claude key?', 'It is deleted from Windows Credential Manager. ORA answers everything locally until you add one again.', 'Remove')) engine.claudeKeyClear(); };
    setTimeout(() => this.render(), 0);
    return r;
  },
  sub(t) { const el = $('cl-sub'); if (el) el.textContent = t; },
  render(st, quiet) {
    if (st) { this.st = st; if (st.verify && !quiet) this.verify = st.verify; }
    const s = this.st; if (!s) return;
    const money = `$${(s.month_usd || 0).toFixed(2)} of $${(s.cap || 0).toFixed(0)} this month${s.calls ? ` · ${s.calls} call${s.calls === 1 ? '' : 's'}` : ''}`;
    let head;
    if (s.key_error) head = `Credential Manager error: ${s.key_error}`;
    else if (!s.key_saved) head = 'No key saved — “Think hard …” and hand-offs answer locally.';
    else if (this.verify && this.verify.ok === false) head = `Saved, but the check failed: ${this.verify.spoken || this.verify.detail || this.verify.kind}`;
    else if (this.verify && this.verify.ok) head = `Saved · verified${this.verify.model_listed === false ? ` (${s.model} not listed for this key)` : ''}`;
    else head = 'Saved in Windows Credential Manager';
    this.sub(`${head} · ${money}${s.enabled ? '' : ' · hand-offs off'}`);
    const row = $('cl-row'); if (row) row.classList.toggle('warn', !!(s.key_error || (this.verify && this.verify.ok === false)));
  },
  turn(m) {
    if (m.state === 'asking') { this.turns[m.turn] = { asking: true }; capKeys(this.turns, 64); rail.setSub('asking Claude…'); return; }
    if (m.state === 'searching') { rail.setSub('Claude is searching the web…'); return; }
    this.turns[m.turn] = m; capKeys(this.turns, 64);
    if (this.st && m.month_usd != null) { this.st.month_usd = m.month_usd; this.st.calls = (this.st.calls || 0) + 1; this.render(); }
    this.badge(m.turn, m);
  },
  badge(turnId, c) {
    const el = qs(`.turn-ora[data-turn="${turnId}"]`, transcript.col); if (!el) return;
    const meta = qs('.meta', el); if (!meta || qs('.cl-tag', meta)) return;
    const tag = document.createElement('span');
    tag.className = 'tag cl-tag' + (c.ok ? '' : ' warn');
    tag.textContent = c.ok ? (c.searches ? 'Claude · web' : 'Claude') : 'Claude ✕';
    tag.title = c.ok ? `${c.model} · ${c.in || 0} in / ${c.out || 0} out tokens${c.searches ? ` · ${c.searches} web search${c.searches === 1 ? '' : 'es'}` : ''} · ${((c.ms || 0) / 1000).toFixed(1)} s` : `Claude failed (${c.error}) — answered locally`;
    meta.appendChild(tag);
    if (c.usd) { const cost = document.createElement('small'); cost.className = 'cl-cost'; cost.textContent = `$${c.usd.toFixed(c.usd < 0.01 ? 4 : 3)}`; cost.title = 'Cost of this Claude call in US dollars'; meta.appendChild(cost); }
  },
};
