// ORA input meter (A5.1) — the transport's mic meter, switchable between six styles:
// Classic (the old mic + VAD bars) and the five from the "ORA Input Meter" mockups:
// Ember Line · Voice Comb · Trail · Halo · Filament.
// Reads the browser's own mic tap every frame (engine.voiceSignal('mic')), so it moves with the
// syllable instead of the server's ~20 Hz mic_level. Gated = VAD probability above the threshold
// (server `meter` events + the vad_threshold setting): grey for noise, accent for speech.
export const METERS = [['classic', 'Classic'], ['line', 'Ember Line'], ['comb', 'Voice Comb'], ['trace', 'Trail'], ['halo', 'Halo'], ['scope', 'Filament']];
export const METER_IDS = METERS.map(([k]) => k);
export const METER_DEFAULT = 'line';

const GREY = [139, 144, 154], DIM = [86, 91, 100], TRACK = [14, 15, 18], WHITE = [255, 246, 232];
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t | 0, a[1] + (b[1] - a[1]) * t | 0, a[2] + (b[2] - a[2]) * t | 0];
const follow = (v, tgt, dt, up, down) => v + (tgt - v) * (1 - Math.exp(-dt / (tgt > v ? up : down)));
function parseColor(s) {
  s = String(s || '').trim();
  let m = s.match(/^#([0-9a-f]{6})$/i); if (m) { const h = m[1]; return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
  m = s.match(/rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)/i); if (m) return [+m[1], +m[2], +m[3]];
  return [232, 160, 69];
}
function rr(ctx, x, y, w, h, r) { r = Math.max(0, Math.min(r, h / 2, w / 2)); ctx.beginPath(); if (ctx.roundRect) ctx.roundRect(x, y, w, h, r); else ctx.rect(x, y, w, h); }

// draw(ctx, w, h, z, S, t) — z = scale (1 at transport size); S = shared smoothed signal
const R = {
  line(ctx, w, h, z, S) {
    const acc = S.acc, th = Math.max(4, 6 * z), y = h / 2 - th / 2 - 2 * z;
    rr(ctx, 0, y, w, th, th / 2); ctx.fillStyle = rgba(TRACK, 1); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,.06)'; ctx.lineWidth = 1; ctx.stroke();
    if (S.lv > 0.01) {
      const fw = Math.max(th, S.lv * w), gr = ctx.createLinearGradient(0, 0, fw, 0);
      gr.addColorStop(0, rgba(mix(DIM, mix(acc, [0, 0, 0], 0.25), S.g), 1)); gr.addColorStop(1, rgba(mix(GREY, mix(acc, WHITE, 0.35), S.g), 1));
      ctx.save(); ctx.shadowColor = rgba(acc, 0.85 * S.g); ctx.shadowBlur = 10 * z * S.g;
      rr(ctx, 0, y, fw, th, th / 2); ctx.fillStyle = gr; ctx.fill(); ctx.restore();
    }
    if (S.peak > 0.02) { ctx.fillStyle = rgba(mix([200, 204, 210], acc, S.g), 0.9); ctx.fillRect(Math.min(w - 2 * z, S.peak * w), y - 1.5 * z, Math.max(1.5, 1.5 * z), th + 3 * z); }
    const vy = y + th + 3.5 * z, vh = Math.max(1, 1.2 * z);
    ctx.fillStyle = 'rgba(255,255,255,.07)'; ctx.fillRect(0, vy, w, vh);
    ctx.fillStyle = rgba(mix(GREY, acc, S.g), 0.9); ctx.fillRect(0, vy, S.vad * w, vh);
    ctx.fillStyle = 'rgba(236,237,239,.75)'; ctx.fillRect(S.th * w - 0.5 * z, vy - 2 * z, Math.max(1, z), vh + 4 * z);
  },
  comb(ctx, w, h, z, S) {
    const acc = S.acc, n = 12, gap = Math.max(2, 2.5 * z), bw = (w - gap * (n - 1)) / n, mid = h / 2;
    ctx.fillStyle = 'rgba(255,255,255,.05)'; ctx.fillRect(0, mid - 0.5, w, 1);
    for (let i = 0; i < n; i++) {
      const v = Math.min(1, S.bands[i] * 1.15), bh = Math.max(1.5 * z, v * (h - 4 * z)), x = i * (bw + gap);
      ctx.save(); if (S.g > 0.05) { ctx.shadowColor = rgba(acc, 0.7 * S.g * v); ctx.shadowBlur = 8 * z; }
      rr(ctx, x, mid - bh / 2, bw, bh, bw / 2); ctx.fillStyle = rgba(mix(mix(DIM, GREY, v), mix(acc, WHITE, v * 0.4), S.g), 0.55 + 0.45 * v); ctx.fill(); ctx.restore();
    }
  },
  trace(ctx, w, h, z, S) {
    const acc = S.acc, N = 200, mid = h / 2, dx = w / (N - 1), half = h / 2 - 1.5 * z;
    ctx.fillStyle = 'rgba(255,255,255,.05)'; ctx.fillRect(0, mid - 0.5, w, 1);
    for (let pass = 0; pass < 2; pass++) {
      ctx.fillStyle = pass ? rgba(acc, 0.85) : rgba(GREY, 0.45);
      for (let k = N - 1; k > 0; k--) {
        const g = (S.histG(k) + S.histG(k - 1)) / 2; if ((pass === 1) !== (g > 0.5)) continue;
        const x0 = w - k * dx, x1 = x0 + dx, a0 = S.hist(k) * half, a1 = S.hist(k - 1) * half;
        if (a0 < 0.3 && a1 < 0.3) continue;
        ctx.globalAlpha = 0.25 + 0.75 * (1 - k / N);
        ctx.beginPath(); ctx.moveTo(x0, mid - a0); ctx.lineTo(x1, mid - a1); ctx.lineTo(x1, mid + a1); ctx.lineTo(x0, mid + a0); ctx.closePath(); ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    const a = S.lv * half;
    ctx.save(); ctx.shadowColor = rgba(acc, S.g); ctx.shadowBlur = 10 * z;
    ctx.fillStyle = rgba(mix([220, 222, 226], acc, S.g), 1); rr(ctx, w - 2 * z, mid - a - z, 2 * z, 2 * a + 2 * z, z); ctx.fill(); ctx.restore();
  },
  halo(ctx, w, h, z, S) {
    const acc = S.acc, cx = w / 2, cy = h / 2, R0 = Math.min(w, h) / 2 - 1.5 * z, ticks = 32;
    if (S.g > 0.02) {
      const gr = ctx.createRadialGradient(cx, cy, R0 * 0.6, cx, cy, Math.min(w, h) / 2);
      gr.addColorStop(0, rgba(acc, 0)); gr.addColorStop(0.7, rgba(acc, 0.22 * S.g * (0.4 + S.lv))); gr.addColorStop(1, rgba(acc, 0));
      ctx.fillStyle = gr; ctx.fillRect(0, 0, w, h);
    }
    ctx.beginPath(); ctx.arc(cx, cy, R0 - 3.5 * z, 0, Math.PI * 2); ctx.fillStyle = rgba(mix([29, 32, 37], mix(acc, [20, 16, 12], 0.75), S.g), 1); ctx.fill();
    const lit = S.lv * ticks / 2, pk = S.peak * ticks / 2;
    ctx.lineWidth = Math.max(1, 1.6 * z); ctx.lineCap = 'round';
    for (let i = 0; i < ticks; i++) {
      const side = i < ticks / 2 ? i : ticks - 1 - i, ang = Math.PI / 2 + (i < ticks / 2 ? 1 : -1) * (side + 0.5) / (ticks / 2) * Math.PI;
      const on = Math.max(0, Math.min(1, lit - side)), isPk = Math.abs(side - Math.floor(pk)) < 0.5 && pk > 0.6;
      const r1 = R0 - 2.4 * z, r2 = R0 + (on > 0 ? 0.6 * z * on : 0);
      ctx.strokeStyle = isPk ? rgba(mix([220, 222, 226], acc, S.g), 0.9) : on > 0 ? rgba(mix(GREY, mix(acc, WHITE, 0.25), S.g), 0.35 + 0.65 * on) : 'rgba(255,255,255,.12)';
      ctx.beginPath(); ctx.moveTo(cx + Math.cos(ang) * r1, cy + Math.sin(ang) * r1); ctx.lineTo(cx + Math.cos(ang) * r2, cy + Math.sin(ang) * r2); ctx.stroke();
    }
    const s = (R0 - 4 * z) / 11; ctx.save(); ctx.translate(cx, cy); ctx.scale(s, s);
    ctx.strokeStyle = rgba(mix([236, 237, 239], mix(acc, WHITE, 0.4), S.g), 1); ctx.lineWidth = 1.7;
    rr(ctx, -2.6, -6.5, 5.2, 9, 2.6); ctx.stroke();
    ctx.beginPath(); ctx.arc(0, 0, 5, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, 5); ctx.lineTo(0, 7.5); ctx.stroke(); ctx.restore();
  },
  scope(ctx, w, h, z, S, t) {
    const acc = S.acc, mid = h / 2, amp = (h / 2 - 2 * z) * Math.min(1, S.lv * 1.25), N = Math.max(48, Math.round(w / 1.5));
    // O4 #29: one reusable point buffer per meter instead of a fresh array every frame
    const need = (N + 1) * 2; if (!S.pts || S.pts.length < need) S.pts = new Float32Array(need);
    const pts = S.pts;
    for (let i = 0; i <= N; i++) {
      const u = i / N, win = Math.pow(Math.sin(Math.PI * u), 1.6); let y = 0, tot = 0;
      for (let b = 0; b < 12; b++) { const wgt = S.bands[b] + 0.02; y += wgt * Math.sin(u * Math.PI * 2 * (1.2 + b * 0.85) + t * (2.2 + b * 0.9) + b * 1.7); tot += wgt; }
      pts[2 * i] = u * w; pts[2 * i + 1] = mid - (y / tot) * amp * win * 1.6;
    }
    const draw = () => { ctx.beginPath(); ctx.moveTo(pts[0], pts[1]); for (let i = 2; i < need; i += 2) ctx.quadraticCurveTo(pts[i - 2], pts[i - 1], (pts[i - 2] + pts[i]) / 2, (pts[i - 1] + pts[i + 1]) / 2); ctx.stroke(); };
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    if (S.g > 0.02) { ctx.save(); ctx.strokeStyle = rgba(acc, 0.28 * S.g); ctx.lineWidth = 4.5 * z; ctx.shadowColor = rgba(acc, S.g); ctx.shadowBlur = 12 * z; draw(); ctx.restore(); }
    ctx.strokeStyle = rgba(mix([150, 154, 162], mix(acc, WHITE, 0.3), S.g), 0.95); ctx.lineWidth = Math.max(1.2, 1.4 * z); draw();
    ctx.beginPath(); ctx.arc(w - 2.5 * z, mid, 2 * z, 0, Math.PI * 2); ctx.fillStyle = S.g > 0.5 ? rgba(acc, 1) : 'rgba(255,255,255,.14)'; ctx.fill();
  },
};

export class InputMeter {
  /** slot: the .meters element in the transport; button: () => the Listen button */
  constructor(engine, { slot, button, reduced = () => false }) {
    this.engine = engine; this.slot = slot; this.button = button; this.reduced = reduced;
    this.id = 'classic'; this.micOn = false; this.raf = 0; this.running = false; this.last = 0;
    const S = this.S = { lv: 0, raw: 0, peak: 0, peakAt: 0, vad: 0, vadT: 0, g: 0, th: 0.5, acc: [232, 160, 69],
      bands: new Float32Array(12), raw12: new Float32Array(12), hbuf: new Float32Array(240), gbuf: new Float32Array(240), hi: 0, hAcc: 0 };
    S.hist = (k) => S.hbuf[(S.hi - 1 - k + 480) % 240];
    S.histG = (k) => S.gbuf[(S.hi - 1 - k + 480) % 240];
    this.cv = document.createElement('canvas'); this.cv.className = 'imeter'; this.cv.setAttribute('aria-hidden', 'true');
    this.hcv = document.createElement('canvas'); this.hcv.className = 'imeter-halo'; this.hcv.setAttribute('aria-hidden', 'true');
    slot.appendChild(this.cv);
    document.addEventListener('visibilitychange', () => this._kick());
    new MutationObserver(() => { this.readAccent(); this._idle(); }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    new ResizeObserver(() => this._idle()).observe(slot);
    this.cost = []; this.costAt = performance.now();
  }
  set(id) {
    id = METER_IDS.includes(id) ? id : METER_DEFAULT;
    this.id = id;
    const rail = this.slot.closest('.rail');
    if (rail) rail.dataset.meter = id;
    this.readAccent(); this.decorate(); this._idle(); this._kick();
  }
  readAccent() { this.S.acc = parseColor(getComputedStyle(document.documentElement).getPropertyValue('--accent')); }
  setThreshold(th) { if (Number.isFinite(+th)) { this.S.th = Math.max(0, Math.min(1, +th)); this._idle(); } }
  setVad(p) { if (Number.isFinite(+p)) { this.S.vadT = Math.max(0, Math.min(1, +p)); this._kick(); } }
  setMic(on) { this.micOn = !!on; if (!on) this.S.vadT = 0; this._kick(); }
  /** Halo lives on the Listen button: swap its mic icon for the ring. Call after the button is re-rendered. */
  decorate() {
    const b = this.button && this.button(); if (!b) return;
    const svg = b.querySelector('svg.i');
    if (this.id === 'halo') {
      if (svg) svg.style.display = 'none';
      if (this.hcv.parentNode !== b) b.prepend(this.hcv);
      b.classList.add('has-halo');
    } else {
      if (svg) svg.style.display = '';
      this.hcv.remove(); b.classList.remove('has-halo');
    }
    this._idle();
  }
  _fit(cv, w, h) {
    const d = Math.min(devicePixelRatio || 1, 2), W = Math.max(1, Math.round(w * d)), H = Math.max(1, Math.round(h * d));
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; cv.style.width = w + 'px'; cv.style.height = h + 'px'; }
    const ctx = cv.getContext('2d'); ctx.setTransform(d, 0, 0, d, 0, 0); ctx.clearRect(0, 0, w, h); return ctx;
  }
  _draw(t) {
    if (this.id === 'classic') return;
    if (this.id === 'halo') { const ctx = this._fit(this.hcv, 26, 26); R.halo(ctx, 26, 26, 26 / 44, this.S, t); return; }
    const w = Math.max(40, Math.floor(this.slot.clientWidth)), h = 36;   // A5.1c: wide + taller
    R[this.id](this._fit(this.cv, w, h), w, h, 1, this.S, t);
  }
  _idle() { if (!this.running) { try { this._draw(performance.now() / 1000); } catch (e) { /* next frame */ } } }
  _step(dt) {
    const S = this.S;
    S.raw = this.micOn && this.engine.voiceSignal ? this.engine.voiceSignal('mic', S.raw12) : (S.raw12.fill(0), 0);
    S.lv = follow(S.lv, S.raw, dt, 0.010, 0.14);
    const t = performance.now() / 1000;
    if (S.lv >= S.peak) { S.peak = S.lv; S.peakAt = t; } else if (t - S.peakAt > 0.6) S.peak = Math.max(S.lv, S.peak - dt * 0.8);
    S.vad = follow(S.vad, this.micOn ? S.vadT : 0, dt, 0.06, 0.28);
    S.g = follow(S.g, S.vad > S.th ? 1 : 0, dt, 0.04, 0.22);
    for (let i = 0; i < 12; i++) S.bands[i] = follow(S.bands[i], S.raw12[i], dt, 0.012, 0.16);
    S.hAcc += dt; while (S.hAcc >= 1 / 80) { S.hbuf[S.hi] = S.lv; S.gbuf[S.hi] = S.g; S.hi = (S.hi + 1) % 240; S.hAcc -= 1 / 80; }
  }
  _quiet() { const S = this.S; return S.lv < 0.003 && S.g < 0.01 && S.peak < 0.01 && S.vad < 0.01 && (this.id !== 'trace' || S.hbuf.every((x) => x < 0.003)); }
  _kick() {
    const want = this.id !== 'classic' && !document.hidden && (this.micOn || !this._quiet());
    if (want && !this.running) { this.running = true; this.last = 0; this.raf = requestAnimationFrame((ts) => this._frame(ts)); }
  }
  _frame(ts) {
    if (this.last && ts - this.last < 15) { this.raf = requestAnimationFrame((x) => this._frame(x)); return; }   // ~60 fps cap
    const dt = Math.min(0.05, this.last ? (ts - this.last) / 1000 : 0.016); this.last = ts;
    const t0 = performance.now();
    try { this._step(dt); this._draw(ts / 1000); }
    catch (e) { this.running = false; this.engine.send && this.engine.send({ type: 'log', level: 'error', text: `input meter ${this.id}: ${e && e.message}` }); return; }
    this.cost.push(performance.now() - t0);
    if (ts - this.costAt > 30000 && this.cost.length > 30) this._report(ts);
    if (this.id === 'classic' || document.hidden || (!this.micOn && this._quiet())) { this.running = false; this._idle(); return; }
    this.raf = requestAnimationFrame((x) => this._frame(x));
  }
  _report(ts) {
    const c = this.cost.slice().sort((a, b) => a - b), avg = c.reduce((s, x) => s + x, 0) / c.length, p95 = c[Math.floor(c.length * 0.95)];
    // A4 O4: was a log line every 30 s — now on a new style, then every 5 min
    if (this.sentId !== this.id || !(ts - this.sentAt < 300000)) {
      this.engine.send && this.engine.send({ type: 'log', level: avg > 1 ? 'warn' : 'info', text: `input meter: ${this.id} ${avg.toFixed(2)} ms/frame avg, p95 ${p95.toFixed(2)} ms (budget 1 ms)` });
      this.sentId = this.id; this.sentAt = ts;
    }
    this.cost = []; this.costAt = ts;
  }
}
