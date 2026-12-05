// ORA stage (A5 D4 step 1) — the voice-lit light form behind the Talk view.
// Four switchable forms: CRT Tube (2026-10-29 analog reskin, the default: a phosphor sphere
// behind battered tube glass, Sync / Scope), Orb (direction probe), Singularity (round 3:
// Gargantua / Saturn Prime / Pulsar), Point Saturn (round 5: Sync / Individual / Cascade).
// Driven by the real voice: ORA's playback while she speaks, your mic while you talk
// (AnalyserNodes in engine.js → level + 12 pitch bands). Pauses when the tab is hidden,
// one still frame with reduced motion, crossfades between forms, logs its own frame cost.
import * as orb from '/static/orb/orb.js';
import * as singularity from '/static/orb/singularity.js';
import * as saturn from '/static/orb/saturn.js';
import * as crt from '/static/orb/crt.js';
import { METER_IDS, METER_DEFAULT } from '/static/orb/meter.js';

export const FORMS = { crt, orb, singularity, saturn };
export const FORM_ORDER = ['crt', 'orb', 'singularity', 'saturn'];
export const LEVELS = [
  // key, label, min, max, step, unit
  ['glowK', 'Haze', 0, 160, 5, '%'],
  ['react', 'Reactivity', 40, 180, 5, '%'],
  ['smooth', 'Smoothing', 120, 900, 10, 'ms'],
  ['size', 'Point size', 50, 200, 5, '%'],
  ['dof', 'Depth of field', 0, 100, 5, '%'],
];
export const UI_DEFAULTS = { glass: '#0b0807', edge: '#b08a4a', glassOp: 78, blur: 18 };   // 2026-10-29 analog: smoky glass, brass edge

export function formDefaults(id) {
  const m = FORMS[id].meta;
  const colors = {}; for (const [k, , d] of m.colors) colors[k] = d;
  return { mode: m.modes.length ? m.modes[0][0] : '', colors, levels: { ...m.defaults } };
}

export function defaultAppearance() {
  const forms = {}; for (const id of FORM_ORDER) forms[id] = formDefaults(id);
  return { v: 1, on: true, form: 'crt', meter: METER_DEFAULT, forms, ui: { ...UI_DEFAULTS } };
}

/** Merge a saved blob over the defaults (unknown keys dropped, missing keys filled). */
export function normalize(saved) {
  const d = defaultAppearance();
  if (!saved || typeof saved !== 'object') return d;
  const out = { ...d, on: saved.on !== false, form: FORMS[saved.form] ? saved.form : d.form, meter: METER_IDS.includes(saved.meter) ? saved.meter : d.meter, ui: { ...d.ui, ...(saved.ui || {}) } };
  for (const id of FORM_ORDER) {
    const s = (saved.forms || {})[id] || {}, f = d.forms[id], m = FORMS[id].meta;
    out.forms[id] = {
      mode: m.modes.some(([k]) => k === s.mode) ? s.mode : f.mode,
      colors: { ...f.colors, ...Object.fromEntries(Object.entries(s.colors || {}).filter(([k, v]) => k in f.colors && /^#[0-9a-f]{6}$/i.test(v))) },
      levels: { ...f.levels, ...Object.fromEntries(Object.entries(s.levels || {}).filter(([k, v]) => k in f.levels && Number.isFinite(+v)).map(([k, v]) => [k, +v])) },
    };
  }
  return out;
}

export class Stage {
  constructor(host, engine, { reducedMotion = false, anchor = null, place = null } = {}) {
    // host: element the canvas fills (the whole app, behind the glass panels);
    // anchor: element whose centre the light sits in (the open stage between the panels);
    // place (A5 D4): optional (hostRect, anchorRect) → { cx, cy, r } in host px — the D2 layout rule
    // lives in js/stage.js; without it the light sits where it always has.
    this.host = host; this.anchor = anchor || host; this.engine = engine; this.reduced = reducedMotion; this.place = place;
    this.srvState = 'idle'; this.drawState = 'idle'; this.audioAt = -9;
    this.cv = document.createElement('canvas'); this.cv.className = 'stage-cv'; this.cv.setAttribute('aria-hidden', 'true');
    host.prepend(this.cv);
    this.ctx = this.cv.getContext('2d');
    this.state = 'idle'; this.ap = defaultAppearance(); this.r = null; this.formId = '';
    this.bands = new Float32Array(12); this.hist = new Float32Array(480); this.hIdx = 0; this.hAcc = 0;
    this.sig = { a: 0, bands: this.bands, hist: (back) => this._hist(back) };
    this.cost = []; this.costAt = performance.now(); this.lastTs = 0; this.raf = 0; this.running = false;
    this._resize = () => this.resize();
    const ro = new ResizeObserver(this._resize); ro.observe(host); if (this.anchor !== host) ro.observe(this.anchor);
    document.addEventListener('visibilitychange', () => this._kick());
    this._kick();
  }

  _hist(back) { const k = Math.round(back * 120); if (k >= 480) return 0; return this.hist[(this.hIdx - 1 - k + 960) % 480]; }

  apply(ap) {
    this.ap = normalize(ap);
    document.documentElement.dataset.stage = this.ap.on ? 'on' : 'off';
    const ui = this.ap.ui, s = document.documentElement.style;
    const h = (x) => { x = x.replace('#', ''); return [parseInt(x.slice(0, 2), 16), parseInt(x.slice(2, 4), 16), parseInt(x.slice(4, 6), 16)]; };
    const g = h(ui.glass), e = h(ui.edge);
    s.setProperty('--st-glass', `rgba(${g},${(ui.glassOp / 100).toFixed(2)})`);
    s.setProperty('--st-edge', `rgba(${e},.28)`); s.setProperty('--st-edge-2', `rgba(${e},.10)`);
    s.setProperty('--st-blur', `${ui.blur}px`);
    if (this.ap.form !== this.formId) this._switch(this.ap.form); else this._configure();
    this._kick();
  }

  _switch(id) {
    const make = () => {
      this.formId = id;
      this.r = FORMS[id].create(this.ctx);
      this.resize(); this._configure(); this.r.setState(this.state);
      this.cv.classList.remove('fade');
    };
    if (!this.r) return make();
    this.cv.classList.add('fade');                       // CSS opacity transition, then swap
    clearTimeout(this._swapT); this._swapT = setTimeout(make, 260);
  }

  _configure() {
    if (!this.r) return;
    const f = this.ap.forms[this.formId];
    this.r.setColors(f.colors); this.r.setLevels(f.levels); if (f.mode) this.r.setMode(f.mode);
    this.react = (f.levels.react ?? 100) / 100;
    if (this.reduced) this._still();
  }

  // Only ORA's voice moves the light (Grant 2026-10-09: not his). The server's state goes
  // back to idle as soon as the reply is rendered, while the browser is still playing it —
  // so "speaking" here means "ORA's audio is audible right now", read from the playback tap.
  setState(s) { this.srvState = s; this._syncState(); if (this.reduced) this._still(); }
  _syncState() {
    const now = performance.now() / 1000;
    let s = (now - this.audioAt < 0.6) ? 'speaking' : this.srvState;
    if (s === 'listening') s = 'idle';
    if (s !== this.drawState) { this.drawState = s; this.state = s; this.stateAt = now; if (this.r) this.r.setState(s); }
    // forms that can show 'listening' separately (crt) get it on a side channel; the others never see it
    if (this.r && this.r.setListening) this.r.setListening(this.srvState === 'listening' && s !== 'speaking');
  }
  setReduced(on) { this.reduced = !!on; this._kick(); }

  resize() {
    const r = this.host.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    this.W = r.width; this.H = r.height;
    this.cv.width = Math.max(1, r.width * dpr | 0); this.cv.height = Math.max(1, r.height * dpr | 0);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const a = this.anchor.getBoundingClientRect(), p = this.place && this.place(r, a);
    const cx = p ? p.cx : a.left - r.left + a.width / 2, cy = p ? p.cy : a.top - r.top + a.height * 0.47;
    const rad = p ? p.r : Math.max(50, Math.min(a.width * 0.42, a.height * 0.55) * 0.36);
    if (this.r) this.r.resize(r.width, r.height, cx, cy, rad);
    if (this.reduced) this._still();
  }

  _kick() {
    const want = this.ap.on && !document.hidden && !this.reduced;
    if (want && !this.running) { this.running = true; this.lastTs = 0; this.raf = requestAnimationFrame((t) => this._frame(t)); }
    else if (!want && this.running) { this.running = false; cancelAnimationFrame(this.raf); }
    if (this.ap.on && this.reduced) this._still();
  }

  _still() {
    if (!this.r || !this.ap.on) return;
    this.sig.a = this.state === 'speaking' ? 0.4 : 0.12; this.bands.fill(this.sig.a);
    try { this.r.draw(10, 0.05, this.sig); } catch (e) { /* drawn next time */ }
  }

  _signal(dt) {
    let a = 0;
    if (this.engine.voiceSignal) a = this.engine.voiceSignal('out', this.bands);   // ORA's voice only
    else this.bands.fill(0);
    if (a > 0.04) this.audioAt = performance.now() / 1000;
    this._syncState();
    this.level = a;
    a = Math.min(1, a * this.react);
    for (let i = 0; i < 12; i++) this.bands[i] = Math.min(1, this.bands[i] * this.react);
    this.sig.a = a;
    this.hAcc += dt; while (this.hAcc >= 1 / 120) { this.hist[this.hIdx] = a; this.hIdx = (this.hIdx + 1) % 480; this.hAcc -= 1 / 120; }
  }

  _resting() {
    const now = performance.now() / 1000;
    return (this.drawState === 'idle' || this.drawState === 'sleeping') && now - this.audioAt > 2 && now - (this.stateAt || 0) > 2
      && !this.cv.classList.contains('fade');
  }

  _frame(ts) {
    if (!this.running) return;
    // cap at ~60 fps: on a 120/144 Hz monitor every other refresh is skipped (halves the cost, looks the same)
    // A4 O5: at rest (no ORA voice for 2 s, idle/listening/sleeping, no form change) ~30 fps — same slow drift,
    // half the cost (saturn measured 2.4–2.9 ms/frame on wut-da-shop); full rate as soon as audio or a state change arrives
    const gap = this._resting() ? 31 : 15;
    if (this.lastTs && ts - this.lastTs < gap) { this.raf = requestAnimationFrame((x) => this._frame(x)); return; }
    const t = ts / 1000, dt = Math.min(0.05, this.lastTs ? (ts - this.lastTs) / 1000 : 0.016); this.lastTs = ts;
    if (this.r) {
      const t0 = performance.now();
      this._signal(dt);
      // O4 #29: one bad frame used to stop the stage for good. Skip it and keep animating;
      // only a form that fails 60 frames in a row is stopped. Errors are logged once per 10 s.
      try { this.r.draw(t, dt, this.sig); this.drawErrs = 0; }
      catch (e) {
        this.drawErrs = (this.drawErrs || 0) + 1;
        if (!this.errLogAt || ts - this.errLogAt > 10000) {
          this.errLogAt = ts;
          this.engine.send && this.engine.send({ type: 'log', level: 'error', text: `stage ${this.formId}: ${e && e.message} (frame skipped)` });
        }
        if (this.drawErrs >= 60) {
          this.engine.send && this.engine.send({ type: 'log', level: 'error', text: `stage ${this.formId}: 60 failed frames in a row — stage stopped` });
          this.running = false; return;
        }
        this.raf = requestAnimationFrame((x) => this._frame(x)); return;
      }
      this.cost.push(performance.now() - t0);
      if (ts - this.costAt > 30000 && this.cost.length > 30) this._report(ts);
    }
    this.raf = requestAnimationFrame((x) => this._frame(x));
  }

  _report(ts) {
    const c = this.cost.slice().sort((a, b) => a - b), avg = c.reduce((s, x) => s + x, 0) / c.length;
    const p95 = c[Math.min(c.length - 1, Math.floor(c.length * 0.95))], fps = c.length / ((ts - this.costAt) / 1000);   // ~30 at rest since A4 O5
    const f = this.ap.forms[this.formId], key = this.formId + (f.mode ? '/' + f.mode : '');
    // A4 O4: was a log line every 30 s (100 in one run) — now on a new form, then every 5 min
    if (this.sentKey !== key || !(ts - this.sentAt < 300000)) {
      this.engine.send && this.engine.send({ type: 'log', level: avg > 2 ? 'error' : 'info',
        text: `stage: ${key} ${avg.toFixed(2)} ms/frame avg, p95 ${p95.toFixed(2)} ms, ${fps.toFixed(0)} fps (budget 2 ms)` });
      this.sentKey = key; this.sentAt = ts;
    }
    this.cost = []; this.costAt = ts;
  }

  /** Optional drag-to-orbit for forms that support it (Point Saturn). */
  pointer(dx, dy) { if (this.r && this.r.pointer) this.r.pointer(dx, dy); }
}
