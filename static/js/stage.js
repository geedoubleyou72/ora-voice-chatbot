import { $, DEMO, clamp, esc, fmtMs, qs, qsa } from '/static/js/util.js';
import { dock } from '/static/js/layout.js';
import { FORMS, FORM_ORDER, LEVELS, Stage, formDefaults, normalize } from '/static/orb/stage.js';
import { InputMeter, METERS } from '/static/orb/meter.js';
import { app } from '/static/js/bus.js';
import { engine, inputMeter, setInputMeter } from '/static/js/core.js';
import { interviewUI } from '/static/js/panes/memory.js';
// ============================================================================
// appearance (theme / text size / reduced motion) — applied from settings values
// ============================================================================
export const THEMES = ['ember', 'tide', 'volt', 'kammer'];
export function applyAppearance(values) {
  if (!values) return;
  const html = document.documentElement;
  if (THEMES.includes(values.theme)) html.dataset.theme = values.theme;
  if (values.reduced_motion) html.setAttribute('data-reduced-motion', ''); else html.removeAttribute('data-reduced-motion');
  if (typeof stage !== 'undefined' && stage) stageUI.pause(html.dataset.view === 'flows');
  if (values.text_size) { const n = clamp(+values.text_size, 13, 18); $('transcript').style.setProperty('--fs-read', n + 'px'); $('transcript').style.setProperty('--lh-read', Math.round(n * 1.53) + 'px'); }
}
// Theme before the shell shows: /api/settings is an existing GET (schema + values).
if (!DEMO) fetch('/api/settings', { cache: 'no-store' }).then((r) => r.json()).then((s) => applyAppearance(s.values)).catch(() => {});

// ============================================================================
// STAGE (A5 D4 step 1) — the voice-lit light form behind Talk, switchable between the
// three mockup forms (Orb / Singularity / Point Saturn), and its controls at the top of
// Tune › Appearance. Saved to settings.json (`_appearance`) via WS `appearance`.
// ============================================================================
export let stage = null;
export const stageUI = {
  ap: normalize(null), saveT: 0, rafT: 0,
  reduced() { return !!(app.values && app.values.reduced_motion) || matchMedia('(prefers-reduced-motion: reduce)').matches; },
  ready: false,                             // true once the server's appearance (hello) has been applied
  init(saved) {
    this.ap = normalize(saved); this.ready = true;
    // layout rides inside the appearance blob (normalize() only keeps the light's own keys)
    const lay = saved && typeof saved.layout === 'object' ? saved.layout : null;
    if (lay) { this.ap.layout = lay; dock.fromSettings(lay); } else this.ap.layout = dock.state();
    if (!inputMeter) {
      try {
        setInputMeter(new InputMeter(engine, { slot: qs('.meters', $('rail')), button: () => $('listen'), reduced: () => this.reduced() }));
        window.oraMeter = inputMeter;
        if (app.values && app.values.vad_threshold != null) inputMeter.setThreshold(app.values.vad_threshold);
        inputMeter.setMic(!!engine.micOn);
      } catch (e) { engine.send({ type: 'log', level: 'error', text: `input meter failed to start: ${e && e.message}` }); }
    }
    if (inputMeter) inputMeter.set(this.ap.meter);
    if (!stage) {
      try {
        this.hud();
        stage = new Stage($('app'), engine, { reducedMotion: this.reduced(), anchor: $('stage'), place: (h, a) => this.place(h, a) });
        window.oraStage = stage;                 // for the console / headless checks
        setInterval(() => this.tick(), 150);
      } catch (e) { engine.send({ type: 'log', level: 'error', text: `stage failed to start: ${e && e.message}` }); return; }
    }
    stage.apply(this.ap); this.chrome(); stage.setState(app.state || 'idle'); this.render(); this.word(app.state || 'idle');
    this.pause(document.documentElement.dataset.view === 'flows');
    if (!this.bandObs) { this.bandObs = new MutationObserver(() => stage && stage.resize()); this.bandObs.observe($('banners'), { childList: true, subtree: true }); }
  },
  // D2 §2: the light owns the free stage — 64 px telemetry band on top, the caption band (96 px)
  // or the ask card / stage notice (its height + 34) at the bottom; centred in what is left.
  geo: null,
  place(h, a) {
    // stage hidden (Workflows view): keep the last spot; before any, the middle of the window
    if (a.width < 40 || a.height < 120) return this.geo || { cx: h.width / 2, cy: h.height * 0.45, r: Math.max(40, Math.min(h.width * 0.08, h.height * 0.2)) };
    const band = qs('#stage > .askcard:not([hidden]), #stage > #banners:not(:empty)');
    const bottom = band ? band.offsetHeight + 34 : 96, avail = Math.max(80, a.height - 64 - bottom);
    this.geo = { cx: a.left - h.left + a.width / 2, cy: a.top - h.top + 64 + avail * 0.44, r: Math.max(40, Math.min(a.width * 0.151, avail * 0.36)) };
    return this.geo;
  },
  // Workflows view: the stage stops on one still frame behind the dense glass (D2 decision 5)
  pause(on) { if (stage) stage.setReduced(on || this.reduced()); },
  // Tune › Appearance glass tint / opacity / blur / edge → the D2 glass tokens every panel reads
  chrome() {
    const ui = this.ap.ui, st = document.documentElement.style, rgb = (x) => { x = String(x || '').replace('#', ''); return [0, 2, 4].map((i) => parseInt(x.slice(i, i + 2), 16) || 0).join(','); };
    st.setProperty('--glass-tint', rgb(ui.glass)); st.setProperty('--glass-op', (clamp(+ui.glassOp, 0, 90) / 100).toFixed(2)); st.setProperty('--glass-blur', `${clamp(+ui.blur, 0, 40)}px`);
    const e = rgb(ui.edge); st.setProperty('--glass-edge', `rgba(${e},.22)`); st.setProperty('--glass-edge-soft', `rgba(${e},.09)`);
  },
  // the open stage (index.html #stage): telemetry band on top, ORA's state word in the caption band.
  // The appearance button is an icon in the topbar now (D2 decision 7 — it was an accent chip).
  hud() {
    $('appear').onclick = () => { dock.switch('tune'); setTimeout(() => { const el = $('ap-block'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 80); };
    interviewUI.chip();
  },
  metrics(m) {
    if (m.first_audio_ms != null) $('sh-aud').textContent = m.first_audio_ms >= 1000 ? `${(m.first_audio_ms / 1000).toFixed(2)} s` : `${Math.round(m.first_audio_ms)} ms`;
    if (m.ttft_ms != null) $('sh-tok').textContent = `${fmtMs(m.ttft_ms)} ms`;
    if (m.rtf != null) $('sh-rtf').textContent = (+m.rtf).toFixed(2);
  },
  recall(m) { if (m && m.ms != null) $('sh-rec').textContent = `${fmtMs(m.ms)} ms`; },
  // A12: what ORA looked at, beside the state word: looking → thumbnail → fades 5 s after the turn.
  // The thumbnail is a 192 px copy sent for this turn only; it's dropped from the page when it fades.
  vis: { turn: null, t: 0, t2: 0 },
  vision(m) {
    const f = $('sh-vis'), img = $('sh-vis-img'), cap = $('sh-vis-cap'); if (!f) return;
    clearTimeout(this.vis.t); clearTimeout(this.vis.t2); f.classList.remove('fade');
    const scr = m.src === 'screen';
    if (m.state === 'looking') {
      this.vis.turn = m.turn; f.hidden = false; f.classList.add('looking'); img.removeAttribute('src');
      cap.textContent = scr ? 'reading screen' : 'camera on'; $('sh-sub').textContent = scr ? 'looking at your screen' : 'looking through the camera';
    } else if (m.state === 'seen') {
      this.vis.turn = m.turn; f.hidden = false; f.classList.remove('looking');
      if (m.thumb) img.src = m.thumb;
      img.alt = scr ? 'Your screen, as ORA saw it' : 'Camera picture ORA looked at';
      cap.textContent = `${scr ? 'screen' : 'camera'} · ${m.w}×${m.h}`;
    } else if (m.state === 'ask') {
      cap.textContent = 'send to Claude? yes / no';
      this.visEnd((m.wait_s || 20) * 1000);
    } else if (m.state === 'failed') this.visEnd(0);
  },
  visEnd(delay = 5000) {
    const f = $('sh-vis'), img = $('sh-vis-img'); if (!f || f.hidden) return;
    clearTimeout(this.vis.t); clearTimeout(this.vis.t2);
    this.vis.t = setTimeout(() => {
      f.classList.add('fade');
      this.vis.t2 = setTimeout(() => { f.hidden = true; f.classList.remove('fade', 'looking'); img.removeAttribute('src'); this.vis.turn = null; }, 700);
    }, delay);
  },

  word(s) {
    const w = $('sh-word'), sub = $('sh-sub'); if (!w) return;
    const L = { speaking: ['Speaking', 'ORA'], listening: ['Listening', 'go ahead'], thinking: ['Thinking', (app.health && app.health.llm && app.health.llm.model) || 'local model'],
                painting: ['Painting', 'ComfyUI'], sleeping: ['Sleeping', 'say the wake phrase'], idle: ['Ready', 'press L or start talking'] };
    const [a, b] = L[s] || [s || 'Ready', ''];
    w.textContent = a; sub.textContent = b;
  },
  tick() {
    if (!stage) return;
    const speaking = stage.drawState === 'speaking';
    if (speaking && $('sh-word').textContent !== 'Speaking') this.word('speaking');
    else if (!speaking && $('sh-word').textContent === 'Speaking' && app.state !== 'speaking') this.word(app.state || 'idle');
  },
  remote(data) { const lay = this.ap.layout; this.ap = normalize(data); this.ap.layout = (data && data.layout) || lay; if (stage) stage.apply(this.ap); this.chrome(); if (inputMeter) inputMeter.set(this.ap.meter); this.render(); },
  push(live = true) {                       // live: repaint now (rAF-throttled), persist after 500 ms of quiet
    if (live && stage) { cancelAnimationFrame(this.rafT); this.rafT = requestAnimationFrame(() => { stage.apply(this.ap); this.chrome(); }); }
    clearTimeout(this.saveT); this.saveT = setTimeout(() => engine.send({ type: 'appearance', data: this.ap }), 500);
  },
  row() { const r = document.createElement('div'); r.className = 'ap-block'; r.id = 'ap-block'; setTimeout(() => this.render(), 0); return r; },
  render() {
    const el = $('ap-block'); if (!el) return;
    const ap = this.ap, id = ap.form, f = ap.forms[id], m = FORMS[id].meta;
    const seg = (g, items, cur) => `<div class="ap-seg" role="group" data-g="${g}">${items.map(([k, l]) => `<button type="button" data-v="${esc(k)}" aria-pressed="${k === cur}">${esc(l)}</button>`).join('')}</div>`;
    const color = (scope, k, l, v) => `<label class="ap-c"><span>${esc(l)}</span><input type="color" data-scope="${scope}" data-k="${k}" value="${esc(v)}"><code>${esc(v)}</code></label>`;
    const range = (scope, k, l, mn, mx, st, u, v) => `<label class="ap-r"><span>${esc(l)}</span><input type="range" data-scope="${scope}" data-k="${k}" data-u="${u}" min="${mn}" max="${mx}" step="${st}" value="${v}"><output>${v}${u}</output></label>`;
    const presets = Object.entries(m.presets || {});
    el.innerHTML = `
      <div class="ap-row"><div class="lab"><b>Stage</b><small>Voice-lit light behind the conversation</small></div>${seg('on', [['on', 'On'], ['off', 'Off']], ap.on ? 'on' : 'off')}</div>
      <div class="ap-row stack"><div class="lab"><b>Input meter</b><small>Your mic in the transport bar · lights up when ORA hears speech</small></div>${seg('meter', METERS, ap.meter)}</div>
      <div class="ap-body"${ap.on ? '' : ' hidden'}>
        <div class="ap-row"><div class="lab"><b>Form</b></div>${seg('form', FORM_ORDER.map((k) => [k, FORMS[k].meta.label]), id)}</div>
        ${m.modes.length ? `<div class="ap-row"><div class="lab"><b>${id === 'saturn' ? 'Resonance' : id === 'crt' ? 'Tube' : 'Scene'}</b></div>${seg('mode', m.modes, f.mode)}</div>` : ''}
        ${presets.length ? `<div class="ap-sub">Presets</div><div class="ap-presets">${presets.map(([n, p]) => `<button type="button" data-preset="${esc(n)}"><i style="background:${esc(p.ring2 || p.glow || p.accent || p.core || '#888')}"></i>${esc(n)}</button>`).join('')}</div>` : ''}
        <div class="ap-sub">Scene colors</div>
        <div class="ap-grid">${m.colors.map(([k, l]) => color('form', k, l, f.colors[k])).join('')}</div>
        <div class="ap-sub">Glass</div>
        <div class="ap-grid">${color('ui', 'glass', 'Glass tint', ap.ui.glass)}${color('ui', 'edge', 'Panel border', ap.ui.edge)}</div>
        ${range('ui', 'glassOp', 'Glass opacity', 0, 90, 1, '%', ap.ui.glassOp)}${range('ui', 'blur', 'Blur', 0, 40, 1, 'px', ap.ui.blur)}
        <div class="ap-sub">Levels</div>
        ${LEVELS.filter(([k]) => k in f.levels).map(([k, l, mn, mx, st, u]) => range('form', k, (m.levelLabels && m.levelLabels[k]) || l, mn, mx, st, u, f.levels[k])).join('')}
        <div class="ap-foot"><span>Saved per form · settings.json</span><button type="button" class="btn sm ghost" id="ap-reset">Reset ${esc(m.label)}</button></div>
      </div>`;
    qsa('.ap-seg', el).forEach((g) => qsa('button', g).forEach((b) => { b.onclick = () => this.pick(g.dataset.g, b.dataset.v); }));
    qsa('[data-preset]', el).forEach((b) => { b.onclick = () => { Object.assign(f.colors, m.presets[b.dataset.preset]); this.push(); this.render(); }; });
    qsa('input[data-k]', el).forEach((inp) => inp.addEventListener('input', () => {
      const tgt = inp.dataset.scope === 'ui' ? ap.ui : (inp.type === 'color' ? f.colors : f.levels);
      tgt[inp.dataset.k] = inp.type === 'range' ? +inp.value : inp.value;
      const o = inp.parentElement.querySelector('output, code'); if (o) o.textContent = inp.type === 'range' ? inp.value + inp.dataset.u : inp.value;
      this.push();
    }));
    const rs = $('ap-reset'); if (rs) rs.onclick = () => { ap.forms[id] = formDefaults(id); this.push(); this.render(); };
  },
  pick(g, v) {
    const ap = this.ap;
    if (g === 'meter') { ap.meter = v; if (inputMeter) inputMeter.set(v); engine.log('info', `input meter → ${v} (mic ${engine.micOn ? 'on' : 'off'})`); }
    else if (g === 'on') ap.on = v === 'on';
    else if (g === 'form') ap.form = v;
    else if (g === 'mode') {
      const f = ap.forms[ap.form], md = (FORMS[ap.form].meta.modeDefaults || {})[v];
      f.mode = v;
      if (md) { Object.assign(f.colors, md.colors || {}); Object.assign(f.levels, md.levels || {}); }   // each Singularity scene has its own palette
    }
    this.push(); this.render();
  },
};
