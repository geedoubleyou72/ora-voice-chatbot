import { $, esc, icon, qs } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { confirmDialog, toasts } from '/static/js/notify.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { transport } from '/static/js/transport.js';
// ============================================================================
// VOICEPRINT — speaker verification (A3 → A13 v2). A row at the top of Tune › Ears
// plus the enrollment sheet: 4 rounds of read lines (normal · quiet · loud ·
// leaning back) + 6 short words, one utterance each. One print per microphone;
// the done screen shows the bars it picked per line length and lets any round
// be redone.
// A13 S2: "Recently ignored" under the row (▶ play · That was me), and a Stats
// sheet — accept rate over 7 days, bars, learned clips, Reset learned.
// ============================================================================
const BUCKET = { short: 'Short words', mid: 'Short lines', long: 'Sentences' };
const fmt = (x) => (typeof x === 'number' ? x.toFixed(2) : '—');

export const voiceprint = {
  st: null, ignored: 0, last: null, dlg: null, warned: new Set(), redo: null, items: [], sdlg: null, playing: null,
  row() {
    const wrap = document.createElement('div'); wrap.className = 'vp-wrap';
    const r = document.createElement('div'); r.className = 'row vp-row'; r.id = 'vp-row';
    r.innerHTML = `<div class="lab"><b>Voiceprint</b><small id="vp-sub">checking…</small></div><div class="ctl span2 vp-acts" id="vp-acts"></div><span></span>`;
    const ig = document.createElement('div'); ig.className = 'vp-ign'; ig.id = 'vp-ign'; ig.hidden = true;
    wrap.append(r, ig);
    setTimeout(() => this.ignoredList(this.items), 0);
    return wrap;
  },
  rounds() { return (this.st && this.st.rounds) || []; },
  render(st) {
    if (st !== undefined && st !== null) { this.st = st; this.micNotice(); }
    const s = this.st, sub = $('vp-sub'), acts = $('vp-acts'); if (!sub || !acts) return;
    if (!s) { sub.textContent = 'voice matching unavailable on this server'; acts.innerHTML = ''; return; }
    const mic = s.mic || 'this mic';
    if (!s.enrolled) {
      sub.textContent = s.error ? `matcher failed: ${s.error}` : `Not set up — ORA answers any voice. Read 30 short lines (~2 min) on ${mic} to teach it yours.`;
      acts.innerHTML = `<button class="btn sm primary" id="vp-learn">${icon('mic')}Learn my voice</button>`;
    } else {
      const bits = [];
      if (s.mic_has_print) bits.push(`${mic} · ${s.n} clips · ${s.quality || '—'}`);
      else if (s.legacy) bits.push(`Old 5-line print (${s.quality || '—'}) — learn ${mic} for per-length matching`);
      else bits.push(`No print for ${mic} yet — using ${s.using}`);
      if (s.mic_has_print && s.bars && s.bars.long != null) bits.push(`bars ${fmt(s.bars.short)} / ${fmt(s.bars.mid)} / ${fmt(s.bars.long)}`);
      if (s.mic_has_print) bits.push(s.learning ? `${s.learned || 0} learned` : 'learning off');
      bits.push(s.active ? 'active' : !s.only_me ? 'off (switch below)' : s.loaded ? 'active' : s.error ? 'matcher failed' : 'loading matcher…');
      if (this.ignored) bits.push(`${this.ignored} ignored this session`);
      if (this.last) bits.push(`last ${fmt(this.last.score)} / bar ${fmt(this.last.bar)}`);
      sub.textContent = bits.join(' · ');
      const learn = s.mic_has_print ? `${icon('refresh')}Re-learn` : `${icon('mic')}Learn this mic`;
      acts.innerHTML = `<button class="btn sm${s.mic_has_print ? '' : ' primary'}" id="vp-learn">${learn}</button>`
        + (s.mic_has_print ? `<button class="btn sm ghost" id="vp-rounds" title="Show this print's rounds and redo one">Rounds</button>` : '')
        + `<button class="btn sm ghost" id="vp-stats" title="How often ORA took your lines as you — last 7 days">${icon('gauge')}Stats</button>`
        + `<button class="btn sm ghost" id="vp-del" title="Delete this mic's voiceprint" aria-label="Delete voiceprint">${icon('trash')}</button>`;
      $('vp-del').onclick = async () => {
        const what = s.mic_has_print ? `the voiceprint for ${mic}` : s.legacy ? 'the old 5-line voiceprint' : null;
        if (!what) { toasts.show('info', 'Nothing to delete here', `${mic} has no print of its own — ORA is borrowing ${s.using}. Switch to that mic to delete it.`); return; }
        if (await confirmDialog('Delete voiceprint?', `Deletes ${what}. Prints for other mics stay.`, 'Delete')) engine.voiceprintDelete();
      };
      const rb = $('vp-rounds'); if (rb) rb.onclick = () => this.showRounds();
      $('vp-stats').onclick = () => this.openStats();
    }
    $('vp-learn').onclick = () => this.open();
  },
  // a mic without its own print (once per mic per page load, only when Only me is on)
  micNotice() {
    const s = this.st;
    if (!s || !s.enrolled || s.mic_has_print || !s.mic_key || this.warned.has(s.mic_key)) return;
    if (!(app.values && app.values.speaker_only_me)) return;
    this.warned.add(s.mic_key);
    toasts.show('info', `No voiceprint for ${s.mic || 'this mic'}`, `ORA matches you against ${s.legacy ? 'your old 5-line print' : `your ${s.using} print`} meanwhile. Learn this mic (~2 min) so it knows how you sound on it.`,
      { actions: [{ label: 'Learn this mic', cls: 'primary', run: () => this.open() }] });
  },
  // A13 S3 (Grant 2026-10-12): an ignored line alone proves nothing — a TV or clip gets ignored too, and
  // that's the gate working. Re-learn is suggested only when YOU say a line was yours: two "That was me"
  // claims (button or voice) inside 10 min = the print doesn't fit this mic/room.
  misses: [],
  claims: [],
  missed(m) { this.last = m; },
  claimed(m) {
    m = m || this.last || {};
    const now = Date.now(); this.claims = this.claims.filter((t) => now - t < 600000); this.claims.push(now);
    if (this.claims.length < 2) return;
    this.claims = [];
    const s = this.st || {}, mic = s.mic ? ` on ${s.mic}` : '';
    const why = s.mic_has_print ? 'Re-learn it here, redo a round, or nudge the bars down (Tune › Advanced).' : 'This mic has no print of its own — learn it here.';
    toasts.show('warn', 'Not recognising your voice', `You told ORA twice in 10 min that an ignored line was you${mic}${m.score != null ? ` (last match ${fmt(m.score)}, needed ${fmt(m.bar)})` : ''}. ${why}`,
      { actions: [{ label: s.mic_has_print ? 'Re-learn my voice' : 'Learn this mic', cls: 'primary', run: () => this.open() }, { label: 'Open Tune › Ears', cls: 'ghost', keep: true, run: () => { dock.switch('tune'); setTimeout(() => { const r = $('vp-learn'); if (r) r.scrollIntoView({ block: 'center' }); }, 60); } }] });
    engine.log('warn', `voice: claimed twice in 10 min${mic} — re-learn suggested`);
  },
  // ---- A13 S2: recently ignored (RAM on the server, 2 min) — ▶ play · That was me
  ignoredList(items) {
    this.items = items || [];
    const el = $('vp-ign'); if (!el) return;
    el.hidden = !this.items.length;
    if (!this.items.length) { el.innerHTML = ''; return; }
    el.innerHTML = `<div class="vp-ign-h"><b>Recently ignored</b><small>kept 2 min · nothing saved to disk</small></div>`
      + this.items.map((x) => `<div class="vp-ign-r" data-id="${x.id}"><button class="btn sm ghost" data-play="${x.id}" title="Play it" aria-label="Play the ignored line">${icon('play')}</button>`
        + `<span class="vp-ign-t" title="${esc(BUCKET[x.bucket] || '')} · matched ${fmt(x.score)}, needed ${fmt(x.bar)}">${x.secs.toFixed(1)} s · <b>${fmt(x.score)}</b> / ${fmt(x.bar)}</span>`
        + `<small class="vp-ign-ago">${x.ago < 60 ? `${x.ago} s ago` : `${Math.round(x.ago / 60)} min ago`}</small>`
        + `<button class="btn sm" data-me="${x.id}" title="Learn it as your voice and answer it now">${icon('check')}That was me</button></div>`).join('');
    el.querySelectorAll('[data-play]').forEach((b) => { b.onclick = () => { this.playing = Number(b.dataset.play); b.classList.add('on'); engine.voiceClip(this.playing); }; });
    el.querySelectorAll('[data-me]').forEach((b) => { b.onclick = () => this.claim(Number(b.dataset.me)); });
    if (this.sdlg && this.sdlg.open) this.stats(null);
  },
  claim(id) {
    engine.thatWasMe(id);
    const hit = this.items.find((x) => x.id === id) || null;
    this.items = this.items.filter((x) => x.id !== id); this.ignoredList(this.items);
    engine.log('info', `voice: That was me (line ${id})`);
    this.claimed(hit);
  },
  async clip(m) {
    document.querySelectorAll('[data-play].on').forEach((b) => b.classList.remove('on'));
    if (m.gone) { toasts.show('info', 'That line is gone', 'Ignored lines are kept for 2 minutes.'); this.items = this.items.filter((x) => x.id !== m.id); this.ignoredList(this.items); return; }
    try { await engine.playClip(m); } catch (e) { engine.log('error', `voice: clip playback failed: ${e && (e.message || e)}`); }
  },
  // ---- A13 S2: stats sheet
  openStats() {
    if (!this.sdlg) {
      const d = document.createElement('dialog'); d.className = 'confirm enroll vp-stats'; d.id = 'vp-stats-dlg';
      d.innerHTML = `<h3 id="vs-title">Voiceprint — last 7 days</h3><div id="vs-body" aria-live="polite"><p class="en-note">Loading…</p></div><div class="acts"><button class="btn sm ghost" id="vs-reset" title="Forget the learned clips; your enrolled lines stay">${icon('reset')}Reset learned</button><button class="btn sm primary" id="vs-close">Done</button></div>`;
      document.body.appendChild(d);
      qs('#vs-close', d).onclick = () => d.close();
      qs('#vs-reset', d).onclick = async () => { if (await confirmDialog('Reset learned clips?', 'ORA forgets the lines it learned from your talking on this mic. Your 30 enrolled lines stay.', 'Reset')) engine.learnedReset(); };
      this.sdlg = d;
    }
    $('vs-body').innerHTML = '<p class="en-note">Loading…</p>';
    if (!this.sdlg.open) this.sdlg.showModal();
    engine.voiceStats();
  },
  stats(m) {
    if (m) this.st_ = m;
    m = this.st_; const body = $('vs-body'); if (!m || !body) return;
    if (m.error) { body.innerHTML = `<p class="en-note">Couldn’t read logs/metrics/speaker.jsonl: ${esc(m.error)}</p>`; return; }
    const pct = (x) => (x == null ? '—' : `${Math.round(x * 100)}%`);
    const bb = m.by_bucket || {}, bars = m.bars || {};
    $('vs-title').textContent = `Voiceprint — ${m.mic || 'this mic'} · last 7 days`;
    const none = !m.lines;
    body.innerHTML = `<div class="en-bars vs-kpi">`
      + `<span><small>Taken as you</small><b>${pct(m.rate)}</b><em>${m.lines} line${m.lines === 1 ? '' : 's'}</em></span>`
      + `<span><small>Ignored</small><b>${m.ignored}</b><em>${m.would_ignore ? `+ ${m.would_ignore} with Only me off` : 'with Only me on'}</em></span>`
      + `<span><small>Learned clips</small><b>${m.learned}<i>/${m.learn_max}</i></b><em>${m.learning ? (m.last_learned ? `last ${esc(m.last_learned.slice(5, 16))}` : 'none yet') : 'learning off'}</em></span></div>`
      + (none ? `<p class="en-note">No lines scored against ${m.print ? 'this print' : 'a new-style print'} yet${m.print ? '' : ' — learn this mic first'}. Talk to ORA and check back.</p>`
        : `<table class="en-tab"><thead><tr><th>Line length</th><th>Lines</th><th>Taken as you</th><th>Bar</th></tr></thead><tbody>`
        + ['short', 'mid', 'long'].map((k) => `<tr class="${bb[k] && bb[k].rate != null && bb[k].rate < 0.8 ? 'weak' : ''}"><td>${BUCKET[k]}</td><td>${(bb[k] || {}).n || 0}</td><td>${pct((bb[k] || {}).rate)}</td><td>${fmt(bars[k])}</td></tr>`).join('')
        + `</tbody></table>`)
      + `<p class="en-note">${m.since ? `Since ${esc(m.since)}. ` : ''}A line joins the learned clips when it’s 2 s or longer, ORA was quiet, and it matches your enrolled voice at ${fmt(m.learn_bar)} or better. Short words below 80% → redo the Short words round or nudge the bars down (Tune › Advanced).</p>`
      + (this.items.length ? `<p class="en-note">${this.items.length} ignored line${this.items.length > 1 ? 's' : ''} waiting under Tune › Ears › Voiceprint — ▶ to hear, That was me to answer.</p>` : '');
    $('vs-reset').disabled = !m.learned;
  },
  sheet() {
    if (this.dlg) return this.dlg;
    const d = document.createElement('dialog'); d.className = 'confirm enroll'; d.id = 'enroll';
    d.innerHTML = `<h3 id="en-title">Learn my voice</h3><div class="en-rounds" id="en-rounds"></div><p class="en-say" id="en-say"></p><blockquote class="en-line" id="en-line"></blockquote><p class="en-note" id="en-note" aria-live="polite"></p><div class="en-result" id="en-result" hidden></div><div class="acts"><button class="btn sm ghost" id="en-cancel">Cancel</button><button class="btn sm primary" id="en-done" hidden>Done</button></div>`;
    document.body.appendChild(d);
    qs('#en-cancel', d).onclick = () => { engine.enrollCancel(); d.close(); };
    qs('#en-done', d).onclick = () => d.close();
    d.oncancel = (e) => { e.preventDefault(); if (!$('en-done').hidden) { d.close(); return; } engine.enrollCancel(); d.close(); };
    this.dlg = d; return d;
  },
  // round chips: name + n/6, the live one pulsing; a redo shows only its round
  chips(m) {
    const R = this.rounds(); if (!R.length) return '';
    const only = m && m.redo != null ? [m.redo] : R.map((_, i) => i);
    return only.map((i) => {
      const r = R[i], n = r.lines.length;
      let did = 0, cls = '';
      if (m && m.round != null) { if (i < m.round) { did = n; cls = 'done'; } else if (i === m.round) { did = (m.in_round || 1) - 1; cls = 'live'; } }
      if (m && m.state === 'done') { did = n; cls = 'done'; }
      return `<span class="en-chip ${cls}"><b>${esc(r.name)}</b><i style="--p:${(did / n) * 100}%"></i><small>${did}/${n}</small></span>`;
    }).join('');
  },
  paint({ title, say, line, note, done, short, m }) {
    const d = this.sheet();
    $('en-title').textContent = title || `Learn my voice${this.st && this.st.mic ? ` — ${this.st.mic}` : ''}`;
    $('en-rounds').innerHTML = this.chips(m);
    $('en-say').textContent = say || ''; $('en-line').textContent = line || ''; $('en-line').hidden = !line;
    $('en-line').classList.toggle('word', !!short);
    $('en-note').textContent = note || '';
    if (!done) { $('en-result').hidden = true; $('en-result').innerHTML = ''; }
    $('en-done').hidden = !done; $('en-cancel').hidden = !!done;
    if (!d.open) d.showModal();
  },
  async open(round = null) {
    this.redo = round;
    const R = this.rounds();
    this.paint({ say: 'Loading the voice matcher…', note: 'First time downloads ~80 MB; after that it loads from disk.', m: round != null ? { redo: round } : null });
    if (!engine.micOn) await transport.startMic();
    if (!engine.micOn) { this.dlg.close(); return; }
    engine.enrollStart(round == null ? undefined : round);
    if (round != null && R[round]) engine.log('info', `voice: redo round ${R[round].name}`);
  },
  // the saved print's rounds without re-recording anything
  showRounds() {
    const s = this.st || {};
    this.paint({ title: `Voiceprint — ${s.mic || 'this mic'}`, say: `${s.n} clips · quality ${s.quality || '—'}${s.created ? ` · learned ${s.created.slice(0, 16)}` : ''}`, done: true, m: { state: 'done' } });
    this.result({ bars: s.bars, rounds: s.rounds_report, quality: s.quality });
  },
  result(m) {
    const el = $('en-result'), R = this.rounds();
    const bars = m.bars || {};
    const weak = (m.rounds || []).filter((r) => r.weak).map((r) => r.name);
    el.innerHTML = `<div class="en-bars">${['short', 'mid', 'long'].filter((k) => bars[k] != null).map((k) => `<span><small>${BUCKET[k]}</small><b>${fmt(bars[k])}</b></span>`).join('')}</div>`
      + `<table class="en-tab"><thead><tr><th>Round</th><th>Typical match</th><th>Lowest</th><th></th></tr></thead><tbody>`
      + (m.rounds || []).map((r) => `<tr class="${r.weak ? 'weak' : ''}"><td>${esc(r.name)}${r.weak ? ' <em>weak</em>' : ''}</td><td>${fmt(r.median)}</td><td>${fmt(r.low)}</td><td><button class="btn sm ${r.weak ? 'primary' : 'ghost'}" data-redo="${r.round}" ${R[r.round] ? '' : 'disabled'}>Redo</button></td></tr>`).join('')
      + `</tbody></table>`
      + `<p class="en-note">A line must match at least its bar to count as you (higher while ORA is talking). ${weak.length ? `${weak.join(', ')} varied from the rest — redo ${weak.length > 1 ? 'them' : 'it'} for a sturdier print.` : 'All rounds agree.'}</p>`;
    el.hidden = false;
    el.querySelectorAll('[data-redo]').forEach((b) => { b.onclick = () => this.open(Number(b.dataset.redo)); });
  },
  enrollMsg(m) {
    if (m.state === 'loading') return;
    if (m.state === 'line' || m.state === 'retry') {
      const say = m.short ? `${m.round_name} — word ${m.in_round} of ${m.round_total}. ${m.say}` : `${m.round_name} — line ${m.in_round} of ${m.round_total}. ${m.say}`;
      const note = m.state === 'retry' ? m.reason : m.redo != null ? `Redoing ${m.round_name} only — the other rounds stay.` : `Clip ${m.step + 1} of ${m.total}. Pause after each one; ORA moves on by itself.`;
      this.paint({ say, line: m.line, note, short: m.short, m });
    } else if (m.state === 'done') {
      const what = m.redo != null ? `${(this.rounds()[m.redo] || {}).name || 'Round'} redone` : 'Saved';
      this.paint({ say: `${what} — quality ${m.quality}.`, note: m.archived ? 'Your old 5-line print was moved to _to_delete/.' : '', done: true, m });
      this.result(m);
    } else if (m.state === 'error') this.paint({ say: 'Couldn’t learn your voice.', note: m.error || 'See logs/app.log.', done: true });
    else if (m.state === 'cancelled' && this.dlg && this.dlg.open) this.dlg.close();
  },
};
