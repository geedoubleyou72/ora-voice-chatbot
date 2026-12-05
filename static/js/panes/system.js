import { $, clamp, esc, fmtMs, icon, qsa, whenLabel } from '/static/js/util.js';
import { STAGES } from '/static/js/splash.js';
import { app } from '/static/js/bus.js';
import { confirmDialog, toasts } from '/static/js/notify.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { tune } from '/static/js/panes/tune.js';
import { put, stateBlock, wire } from '/static/js/states.js';
// ============================================================================
// SYSTEM PANE — health, logs, diagnostics, last-10 sparkline
// ============================================================================
const SHORT = { voice: 'Voice', ears: 'Ears', warm: 'Warm-up', llm: 'Brain' };
// Windows exit codes the voice worker dies with (NTSTATUS) — named so the cause line reads
const EXITS = { 3221225477: 'access violation', 3221226505: 'stack buffer overrun', 3221225725: 'stack overflow', 3221225794: 'DLL init failed', '-9': 'killed' };
export const exitName = (c) => `${c}${EXITS[c] ? ` (${EXITS[c]})` : ''}`;
export const systemPane = {
  hist: [], refreshing: false,
  init() {
    $('probe').onclick = () => { this.refreshing = true; this.sub(); engine.probe(); };
    $('openlogs').onclick = () => this.openLogs();
    $('diag').onclick = () => this.copyDiag();
    this.spark(null);
  },
  async openLogs() {
    try { const j = await (await fetch('/api/open_logs', { method: 'POST' })).json(); toasts.show(j.ok ? 'ok' : 'warn', j.ok ? 'Logs folder opened' : 'Couldn’t open the folder', j.path); $('log-path').textContent = j.path; }
    catch (e) { toasts.show('err', 'Couldn’t reach the server', 'The logs folder is logs/ inside the ORA app folder.'); }
  },
  async copyDiag() {
    try {
      const j = await (await fetch('/api/diagnostics')).json();
      try { await navigator.clipboard.writeText(j.text); toasts.show('ok', 'Diagnostics copied', `${j.text.split('\n').length} lines · ${(j.text.length / 1024).toFixed(0)} KB on the clipboard`); }
      catch (e) { toasts.show('warn', 'Clipboard blocked', 'Chrome refused the copy. Click the page once and try again; the text is also in the browser console.'); console.log(j.text); }
    } catch (e) { toasts.show('err', 'Couldn’t fetch diagnostics', 'The server didn’t answer. Relaunch ORA and try again.'); }
  },
  // D2 §7 System: loading = start-up checklist + chart skeleton; error = voice engine stopped / start-up stopped
  booting: false,
  state(h) {
    const t = h.tts || {}, box = $('sys-state');
    const crashes = Array.isArray(t.crashes) ? t.crashes : [];
    let html = '';
    this.booting = !h.ready && !h.error;
    if (this.booting) {
      const idx = Math.max(0, STAGES.findIndex((x) => x[1] === h.stage));
      html = stateBlock({ kind: 'loading', title: 'Starting up', count: h.elapsed_s != null ? `${(+h.elapsed_s).toFixed(1)} s` : '', prog: (idx + .5) / STAGES.length * 100,
        checks: STAGES.map((x, i) => ({ state: i < idx ? 'done' : i === idx ? 'live' : 'todo', label: SHORT[x[0]] || x[0], detail: i === idx ? x[2].replace(/…$/, '') : '' })),
        why: 'You can type now; voice starts when this finishes.' });
    } else if (h.error) {
      html = stateBlock({ kind: 'err', title: 'Start-up stopped', why: 'ORA couldn’t finish starting. The log has the full story.', cause: h.error,
        acts: [{ id: 'ss-diag', label: 'Copy diagnostics', icon: 'copy' }, { id: 'ss-logs', label: 'Open log folder', icon: 'folder' }] });
    } else if (t.gave_up || (!t.alive && !t.ready)) {
      const keeps = t.gave_up || crashes.length >= 2;
      const codes = [...new Set(crashes.map((c) => c.code).filter((c) => c != null))];
      const cause = crashes.length ? `voice worker exited · code ${codes.map(exitName).join(', ') || '?'} · ${crashes.map((c) => c.at).join(', ')}` : (t.error || 'voice worker isn’t running');
      html = stateBlock({ kind: 'err', title: keeps ? 'Voice engine keeps stopping' : 'Voice engine stopped',
        why: t.gave_up ? `ORA restarted it ${Math.max(0, (t.restarts || 1) - 1)} time${t.restarts === 2 ? '' : 's'} and it failed each time, so it has stopped trying. Replies arrive as text until it’s back.` : 'Replies arrive as text until it’s back.',
        cause, acts: [{ id: 'ss-restart', label: 'Restart voice engine', icon: 'refresh', primary: true, retry: true, kbd: 'R' }, { id: 'ss-diag', label: 'Copy diagnostics', icon: 'copy' }, { id: 'ss-logs', label: 'Open log folder', icon: 'folder' }] });
    }
    put(box, html);
    $('sys-status').hidden = this.booting;
    wire({ 'ss-diag': () => this.copyDiag(), 'ss-logs': () => this.openLogs(),
      'ss-restart': (e) => { engine.watchdogRecycle(); const b = e.currentTarget; b.disabled = true; b.innerHTML = `${icon('refresh')}Restarting…`; } });
    if (!this.hist.length) this.spark(null);
  },
  flush() { if (this.stale && this.lastH) this.render(this.lastH); },   // A4 O5: catch up when the pane opens
  sub() { if (dock.tab !== 'system') return; $('dock-sub').textContent = this.refreshing ? 'refreshing…' : 'refreshes every 5 s'; },
  render(h) {
    this.refreshing = false; this.sub(); this.state(h);
    // A4 O5: health lands every 5 s — rebuild only while System is the open pane, and only on a change
    // (a rebuild also closed any "Show details" Grant had open)
    this.lastH = h;
    if (dock.tab !== 'system' || (dock.off && dock.off[dock.view] && dock.off[dock.view].right) || document.hidden) { this.stale = true; return; }
    this.stale = false;
    const g = h.gpu || {}, l = h.llm || {}, s = h.stt || {}, t = h.tts || {};
    const kv = [];
    const stageIdx = h.ready ? 4 : Math.max(0, STAGES.findIndex((x) => x[1] === h.stage));
    const boot = h.ready ? `<span class="line"><span class="dot"></span><span>ready in ${h.boot_s != null ? h.boot_s + ' s' : '—'}</span></span>` : `<span class="line"><span class="dot ${h.error ? 'err' : 'warn'}"></span><span>${esc(h.error ? 'startup stopped' : h.stage || 'starting')}</span></span>`;
    kv.push(['Boot', boot + `<div class="bootline">${STAGES.map((x, i) => `<i class="${h.error && i === stageIdx ? 'failed' : i < stageIdx ? 'done' : i === stageIdx ? 'live' : ''}" title="${x[0]}"></i>`).join('')}</div>` + (h.error ? `<span class="mono wrap">${esc(h.error)}</span>` : '')]);
    if (g.ok) {
      const used = g.used_gb ?? (g.total_gb - g.free_gb), pct = g.total_gb ? clamp(used / g.total_gb * 100, 0, 100) : 0;
      kv.push(['GPU', `<span>${esc(g.name)}</span><div class="vram" title="${used.toFixed(1)} GB used of ${g.total_gb}"><i class="a" style="width:${pct.toFixed(1)}%"></i></div><span class="legend"><span><i style="background:var(--accent)"></i>used ${used.toFixed(1)}</span><span><i style="background:var(--line-strong)"></i>free ${(+g.free_gb).toFixed(1)}</span><span>of ${g.total_gb} GB</span></span>`]);
    } else kv.push(['GPU', `<span class="line"><span class="dot off"></span><span>${g.name === 'cpu' ? 'no CUDA device — running on CPU' : 'not available'}</span></span>${g.error ? `<span class="mono wrap">${esc(g.error)}</span>` : ''}`]);
    // A18 R2: the row names whichever server runs the brain (Ollama / LM Studio) and what it holds
    const be = l.backend || 'LM Studio', ol = be === 'Ollama';
    const url = (l.url || (ol ? app.values.ollama_url : app.values.llm_base_url) || '').replace(/^https?:\/\//, '').replace(/\/v1\/?$/, '');
    const nLoaded = (l.loaded || []).length, nAll = (l.models || []).length;
    const held = ol ? `${nLoaded} loaded · ${nAll} pulled${l.version ? ' · v' + l.version : ''}${l.vram_gb != null ? ' · ' + l.vram_gb + ' GB on the GPU' : ''}`
      : `${nAll} model${nAll === 1 ? '' : 's'} loaded`;
    const sw = l.switching ? ` · switching to ${l.switching}` : '';
    const fix = ol ? 'ORA is trying to start it — check Tune › Advanced › Ollama program path' : 'start the server and load a model';
    kv.push(['Brain', l.ok ? `<span class="line"><span class="dot${l.warning ? ' warn' : ''}"></span><span>${esc(be)} · ${esc(l.model || 'no model loaded')}${l.model_type === 'vlm' ? ' · sees pictures' : ''}</span></span><span class="mono">${esc(url)} · ${esc(held + sw)}</span>${l.warning ? `<span class="mono wrap">${esc(l.warning)}</span>` : ''}` : l.ok === false ? `<span class="line"><span class="dot err"></span><span>${esc(be)} not answering</span></span><span class="mono">${esc(url)} · ${esc(fix)}</span>` : `<span class="line"><span class="dot warn"></span><span>not probed yet</span></span>`]);
    kv.push(['Ears', `<span class="line"><span class="dot ${s.model ? '' : 'warn'}"></span><span>Whisper ${esc(s.model || '—')}</span></span><span class="mono">${esc(s.device || '—')} · ${esc(s.compute || '—')} · Silero VAD 32 ms frames</span>`]);
    const voiceName = t.voice ? ((app.voices.find((v) => v.path === t.voice) || {}).name || String(t.voice).split(/[\\/]/).pop()) : 'built-in';
    const tdot = t.ready ? '' : t.alive ? 'warn' : 'err';
    const tstate = t.ready ? 'ready' : t.alive ? 'loading' : 'down';
    let tts = `<span class="line"><span class="dot ${tdot}"></span><span>${esc(t.engine || '—')} · ${tstate}</span></span><span class="mono">${esc(voiceName)} ${t.voice_ok === false ? 'failed' : 'conditioned'} · ${t.sr ? t.sr / 1000 + ' kHz · ' : ''}${t.restarts || 0} restart${t.restarts === 1 ? '' : 's'}</span>`;
    const err = t.voice_ok === false ? t.voice_error : t.error;
    if (err) tts += `<button class="lnk" data-detail>Show details</button><pre class="detail">${esc(err)}</pre>`;
    kv.push(['Voice', tts]);
    kv.push(['Version', `<span class="mono">ora ${esc(h.version || '—')}</span>`]);
    const html = kv.map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${v}</span></div>`).join('');
    if (html === this.kvHtml) return;
    this.kvHtml = html; $('sys-kv').innerHTML = html;
    qsa('#sys-kv [data-detail]').forEach((b) => b.onclick = () => { const d = b.nextElementSibling; d.classList.toggle('on'); b.textContent = d.classList.contains('on') ? 'Hide details' : 'Show details'; });
    const vr = tune.rows.voice_wav; if (vr) tune.voiceDot(vr);
  },
  spark(m) {
    if (m && m.first_audio_ms != null) { this.hist.push(m.first_audio_ms); if (this.hist.length > 10) this.hist.shift(); }
    const sp = $('spark'), lg = $('spark-legend');
    if (!this.hist.length) {
      sp.classList.add('none'); lg.innerHTML = ''; $('spark-card').classList.toggle('bare', !this.booting);
      sp.innerHTML = this.booting ? '<div class="sk sk-chart" aria-hidden="true"></div>'
        : stateBlock({ title: 'No turns yet', why: 'Talk to ORA and each turn’s timing lands here — speech-to-text, first token, first audio.' });
      return;
    }
    sp.classList.remove('none'); $('spark-card').classList.remove('bare');
    const max = Math.max(1400, ...this.hist);
    sp.innerHTML = `<span class="target" style="bottom:${(1000 / max * 100).toFixed(1)}%"></span>` + this.hist.map((v) => `<i class="${v > 1000 ? 'over' : ''}" title="${v} ms" style="height:${(v / max * 100).toFixed(1)}%"></i>`).join('');
    const s = [...this.hist].sort((a, b) => a - b); const med = s[Math.floor((s.length - 1) / 2)], p90 = s[Math.min(s.length - 1, Math.ceil(s.length * .9) - 1)];
    lg.innerHTML = `<span>median <b>${fmtMs(med)}</b></span><span>p90 <b>${fmtMs(p90)}</b></span><span>target 1 000</span>`;
  },
};

// ============================================================================
// LEAK WATCH — resource watchdog (A2). Rendered from health.watchdog (every 5 s,
// redrawn only when a new sample lands). One sparkline per metric over the last
// 30 minutes; a metric the watchdog flagged draws in warn.
// ============================================================================


export const leakWatch = {
  seq: -1, busy: false,
  SERIES: [['Voice RAM', 'worker_rss_mb', 'MB', 0], ['Voice VRAM', 'worker_vram_mb', 'MB', 0], ['Voice handles', 'worker_handles', '', 0],
           ['ORA RAM', 'server_rss_mb', 'MB', 0], ['ORA handles', 'server_handles', '', 0], ['GPU free', 'gpu_free_gb', 'GB', 1]],
  KEYMAP: { worker_rss: 'worker_rss_mb', worker_vram: 'worker_vram_mb', worker_handles: 'worker_handles', server_rss: 'server_rss_mb', server_handles: 'server_handles', server_threads: 'server_threads', gpu_free_gb: 'gpu_free_gb' },
  line(vals) {
    const v = vals.filter((x) => x != null); if (v.length < 2) return '';
    const mn = Math.min(...v), mx = Math.max(...v), span = Math.max(mx - mn, Math.abs(mx) * 0.15, 1e-6), lo = (mn + mx) / 2 - span / 2; // noise under 15% draws flat
    const pts = vals.map((x, i) => x == null ? null : `${(i / (vals.length - 1) * 100).toFixed(2)},${(20 - (x - lo) / span * 18).toFixed(2)}`).filter(Boolean).join(' ');
    return `<polyline points="${pts}" fill="none" vector-effect="non-scaling-stroke"/>`;
  },
  render(w) {
    const box = $('adv-watch'); if (!box) return;
    if (!w) { box.innerHTML = '<div class="mempty">Watchdog not running — it starts once ORA is ready.</div>'; $('adv-watch-sub').textContent = ''; return; }
    if (w.seq === this.seq && !this.busy) return;
    this.seq = w.seq; this.busy = false;
    const S = w.samples || [];
    $('adv-watch-sub').textContent = w.enabled ? `every ${w.interval_s} s · last ${Math.round(S.length * w.interval_s / 60)} min` : 'off';
    const flagged = new Set((w.findings || []).map((f) => this.KEYMAP[f.key]));
    const ST = { ok: ['', 'Steady', 'nothing climbing'], attention: ['warn', 'Climbing', 'watching — see below'], waiting: ['warn', 'Refresh queued', 'waits for a quiet minute between turns'],
                 'gave-up': ['err', 'Auto-refresh stopped', 'kept growing after 3 refreshes — restart ORA'], off: ['off', 'Off', 'WATCHDOG_ENABLED is false'] }[w.status] || ['', w.status, ''];
    let html = `<div class="kv">`;
    html += `<div><span class="k">Status</span><span class="v"><span class="line"><span class="dot ${ST[0]}"></span><span>${ST[1]}</span></span><span class="mono wrap">${ST[2]}</span><span class="mono">auto-refresh ${w.auto ? 'on' : 'off'} · ${w.recycles_last_hour || 0} this hour</span></span></div>`;
    if (S.length < 2) html += `<div><span class="k">Trend</span><span class="v"><span class="mono">${S.length ? 'first sample in — ' : ''}the graphs fill in over the next few minutes</span></span></div>`;
    else for (const [label, key, unit, dec] of this.SERIES) {
      const vals = S.map((r) => r[key]); const v = vals.filter((x) => x != null); if (!v.length) continue;
      const last = v[v.length - 1], d = last - v[0], fmt = (x) => (+x).toFixed(dec);
      const cls = flagged.has(key) ? 'wline hot' : 'wline';
      html += `<div><span class="k">${label}</span><span class="v wrow"><svg class="${cls}" viewBox="0 0 100 22" preserveAspectRatio="none" aria-hidden="true">${this.line(vals)}</svg><span class="mono wnum">${fmt(last)}${unit ? ' ' + unit : ''}<small>${d >= 0 ? '+' : '−'}${fmt(Math.abs(d))}</small></span></span></div>`;
    }
    html += `</div>`;
    const notes = [];
    for (const f of w.findings || []) notes.push(`<li class="${f.kind === 'ceiling' || w.status === 'gave-up' ? 'err' : 'warn'}">${icon('alert')}<span>${esc(f.text)}</span></li>`);
    if (w.last_action && w.last_action.at) notes.push(`<li>${icon('refresh')}<span>Voice engine refreshed ${esc(whenLabel(w.last_action.at.replace(' ', 'T')))} — ${esc(w.last_action.reason)}${w.last_action.before_rss_mb != null ? ` (was ${w.last_action.before_rss_mb} MB)` : ''}</span></li>`);
    if (w.reaped && w.reaped.length) notes.push(`<li>${icon('check')}<span>Closed ${w.reaped.length} voice engine${w.reaped.length === 1 ? '' : 's'} left over from a previous run (pid ${w.reaped.join(', ')})</span></li>`);
    if (notes.length) html += `<ul class="wnotes">${notes.join('')}</ul>`;
    html += `<div class="wfoot"><button class="btn sm" id="watch-recycle">${icon('refresh')}Refresh voice engine now</button><span class="caps plain">about 30 s without a voice</span></div>`;
    box.innerHTML = html;
    $('watch-recycle').onclick = async () => {
      if (!(await confirmDialog('Refresh the voice engine?', 'ORA reloads the voice process from scratch. It can’t speak for about half a minute while the voice re-conditions.', 'Refresh'))) return;
      engine.watchdogRecycle(); this.busy = true; $('watch-recycle').disabled = true; $('watch-recycle').innerHTML = `${icon('refresh')}Refreshing…`;
    };
  },
};
