// ORA CRT Tube — analog reskin (2026-10-29, Approach B). A slightly oval phosphor sphere glowing
// behind the dark glass of an old cathode-ray tube, set in a war-worn bolted metal plate.
// Idle: amber-green phosphor hum + slow drift. Listening: brighter bloom + surface ripple.
// Thinking: soft horizontal sweep + grain. Speaking: voice-driven scope traces and latitude glow
// bands with phosphor persistence (ghost traces fade out, energy follows smoothly).
// Modes: Sync (one voice level drives everything), Scope (12 pitch bands drive bands + trace).
// Same contract as orb.js / saturn.js: no DOM, no rAF — the caller drives draw(t, dt, sig).
// Static pieces (bezel plate, glass + scanlines, face, sprites, grain) are pre-rendered once per
// resize / palette, so a frame is a handful of blits plus a few short paths.

export const meta = {
  id: 'crt', label: 'CRT Tube',
  modes: [['sync', 'Sync'], ['scope', 'Scope']],
  colors: [
    ['bg', 'Background', '#080605'], ['phosphor', 'Phosphor', '#ffb04a'], ['tint', 'Phosphor tint', '#9fd36a'],
    ['glow', 'Bloom', '#ff8f3a'], ['bezel', 'Bezel metal', '#3b3228'], ['scan', 'Scanlines', '#050302'],
  ],
  defaults: { glowK: 80, react: 110, smooth: 420, size: 100, dof: 40 },
  levelLabels: { glowK: 'Bloom', size: 'Tube size', dof: 'Grit & jitter' },
  presets: {
    Amber:      { phosphor: '#ffb04a', tint: '#9fd36a', glow: '#ff8f3a' },
    'P1 Green': { phosphor: '#a6ff8c', tint: '#3fae5a', glow: '#5fdc6a' },
    Ember:      { phosphor: '#ff8a4a', tint: '#e0b25a', glow: '#ff5a2a' },
    Bone:       { phosphor: '#f3e6c8', tint: '#b7c4a0', glow: '#e9c48a' },
  },
};

const TAU = Math.PI * 2, NP = 96, GH = 5;
const hex2 = (h) => { h = String(h || '#000000').replace('#', ''); return [parseInt(h.slice(0, 2), 16) || 0, parseInt(h.slice(2, 4), 16) || 0, parseInt(h.slice(4, 6), 16) || 0]; };
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t | 0, a[1] + (b[1] - a[1]) * t | 0, a[2] + (b[2] - a[2]) * t | 0];
const hash = (i) => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const follow = (v, target, dt, up, down) => v + (target - v) * (1 - Math.exp(-dt / Math.max(1e-3, target > v ? up : down)));
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const WHITE = [255, 248, 236], BLACK = [0, 0, 0];

function defaultCanvas(w, h) {
  w = Math.max(1, Math.ceil(w)); h = Math.max(1, Math.ceil(h));
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r);
  g.lineTo(x + w, y + h - r); g.quadraticCurveTo(x + w, y + h, x + w - r, y + h); g.lineTo(x + r, y + h);
  g.quadraticCurveTo(x, y + h, x, y + h - r); g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y); g.closePath();
}

export function create(ctx, makeCanvas = defaultCanvas) {
  const Pal = {}; let bgHex = '#080605';
  const K = { glow: .8, smooth: .42, size: 1, grit: .4 };
  let W = 0, H = 0, C = { x: 0, y: 0, r: 100 }, mode = 'sync', state = 'idle', dpr = 1;
  let G = null;                                                // tube geometry
  let face = null, glass = null, plate = null, sphere = null, halo = null, sweep = null, roll = null, lampS = null;
  let haze = null, dirty = true;
  const noise = [], pats = [];
  let e = 0, eSlow = 0, think = 0, listen = 0, sleep = 0, speak = 0;
  const be = new Float32Array(12), cur = new Float32Array(NP);
  const ghost = []; for (let i = 0; i < GH; i++) ghost.push(new Float32Array(NP));
  let gIdx = 0, gAcc = 0, jx = 0, jUntil = 0;
  let css = {}, listenOn = false;

  // --- one-time grain tiles -------------------------------------------------
  function buildNoise() {
    for (let k = 0; k < 3; k++) {
      const s = makeCanvas(96, 96), g = s.getContext('2d'), im = g.createImageData(96, 96), d = im.data;
      for (let i = 0; i < d.length; i += 4) { const v = hash(i * .37 + k * 9137) * 255 | 0; d[i] = v; d[i + 1] = v * .92 | 0; d[i + 2] = v * .8 | 0; d[i + 3] = 255; }
      g.putImageData(im, 0, 0); noise.push(s);
    }
  }

  // --- sprites (palette) ----------------------------------------------------
  function radialSprite(size, stops, fx = .5, fy = .5) {
    const s = makeCanvas(size, size), g = s.getContext('2d');
    const gr = g.createRadialGradient(size * fx, size * fy, 0, size / 2, size / 2, size / 2);
    for (const [o, c] of stops) gr.addColorStop(o, c);
    g.fillStyle = gr; g.fillRect(0, 0, size, size); return s;
  }
  function buildSprites() {
    const P = Pal.phosphor, T = Pal.tint, Gl = Pal.glow;
    sphere = radialSprite(256, [
      [0, rgba(mix(P, WHITE, .55), 1)], [.22, rgba(mix(P, WHITE, .18), .95)], [.55, rgba(P, .8)],
      [.82, rgba(mix(P, T, .6), .5)], [.94, rgba(T, .28)], [1, rgba(T, 0)],
    ], .40, .36);
    halo = radialSprite(192, [[0, rgba(Gl, .55)], [.35, rgba(Gl, .22)], [.7, rgba(mix(Gl, T, .4), .06)], [1, rgba(Gl, 0)]]);
    lampS = radialSprite(48, [[0, rgba(mix(Gl, WHITE, .5), 1)], [.3, rgba(Gl, .8)], [1, rgba(Gl, 0)]]);
    const band = (c, a) => { const s = makeCanvas(8, 128), g = s.getContext('2d'), gr = g.createLinearGradient(0, 0, 0, 128);
      gr.addColorStop(0, rgba(c, 0)); gr.addColorStop(.5, rgba(c, a)); gr.addColorStop(1, rgba(c, 0)); g.fillStyle = gr; g.fillRect(0, 0, 8, 128); return s; };
    sweep = band(mix(P, T, .35), .9); roll = band(BLACK, .9);
    css = { hot: rgba(mix(P, WHITE, .45), 1), phos: rgba(P, 1), tint: rgba(mix(P, T, .5), 1) };
  }

  // --- geometry + layers (resize / palette) ---------------------------------
  function buildGeo() {
    const r = C.r;
    const rx = r * 1.24, ry = r * .9;
    const pl = { hw: rx + r * .34, top: ry + r * .24, bot: ry + r * .4 };
    G = { r, cx: C.x, cy: C.y, rx, ry, sr: Math.min(ry * .82, r * .56 * K.size), pl,
          px: C.x - pl.hw, py: C.y - pl.top, pw: pl.hw * 2, ph: pl.top + pl.bot, lip: Math.max(4, r * .07) };
  }
  function layer(w, h) { const s = makeCanvas(w * dpr, h * dpr), g = s.getContext('2d'); g.scale(dpr, dpr); return [s, g]; }

  function buildFace() {
    const { rx, ry, r } = G; const [s, g] = layer(rx * 2, ry * 2);
    g.save(); g.translate(rx, ry); g.scale(1, ry / rx);
    const gr = g.createRadialGradient(0, 0, 0, 0, 0, rx);
    gr.addColorStop(0, rgba(mix(Pal.bg, Pal.tint, .10), 1)); gr.addColorStop(.6, rgba(mix(Pal.bg, Pal.tint, .05), 1)); gr.addColorStop(1, rgba(mix(Pal.bg, BLACK, .4), 1));
    g.fillStyle = gr; g.beginPath(); g.arc(0, 0, rx, 0, TAU); g.fill();
    g.restore();
    // screen burn: a faint ghost ring + an old readout burned into the phosphor
    g.strokeStyle = rgba(Pal.phosphor, .035); g.lineWidth = Math.max(2, r * .05);
    g.beginPath(); g.ellipse(rx, ry, G.sr * 1.12, G.sr * 1.08, 0, 0, TAU); g.stroke();
    g.fillStyle = rgba(Pal.phosphor, .03); g.font = `600 ${Math.max(8, r * .09) | 0}px "IBM Plex Mono", monospace`;
    g.textAlign = 'left'; g.fillText('CH 07  SIG ▮▮▮▯', rx * .28, ry * .38); g.fillText('ORA//LINK', rx * 1.18, ry * 1.72);
    face = s;
  }

  function buildGlass() {
    const { rx, ry } = G; const [s, g] = layer(rx * 2, ry * 2);
    g.save(); g.beginPath(); g.ellipse(rx, ry, rx, ry, 0, 0, TAU); g.clip();
    // scanlines
    g.fillStyle = rgba(Pal.scan, .42);
    for (let y = 0; y < ry * 2; y += 3) g.fillRect(0, y, rx * 2, 1.1);
    // curvature vignette (elliptical)
    g.save(); g.translate(rx, ry); g.scale(1, ry / rx);
    const v = g.createRadialGradient(0, 0, rx * .45, 0, 0, rx);
    v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(.75, 'rgba(0,0,0,.28)'); v.addColorStop(1, 'rgba(0,0,0,.82)');
    g.fillStyle = v; g.fillRect(-rx, -rx, rx * 2, rx * 2); g.restore();
    // glass specular — a soft window reflection, upper left, and a weak counter-sheen lower right
    g.save(); g.translate(rx * .62, ry * .5); g.rotate(-.42);
    const sh = g.createLinearGradient(0, -ry * .3, 0, ry * .3);
    sh.addColorStop(0, 'rgba(255,244,228,.10)'); sh.addColorStop(1, 'rgba(255,244,228,0)');
    g.fillStyle = sh; g.beginPath(); g.ellipse(0, 0, rx * .55, ry * .22, 0, 0, TAU); g.fill(); g.restore();
    g.fillStyle = 'rgba(255,236,210,.035)'; g.beginPath(); g.ellipse(rx * 1.45, ry * 1.55, rx * .32, ry * .12, -.4, 0, TAU); g.fill();
    // hairline scratches + dust on the glass
    g.lineCap = 'round';
    for (let i = 0; i < 22; i++) {
      const x = hash(i + 41) * rx * 2, y = hash(i + 97) * ry * 2, l = (8 + hash(i + 7) * 40) * (G.r / 100), a = hash(i + 3) * TAU;
      g.strokeStyle = `rgba(255,240,220,${(.03 + hash(i + 11) * .06).toFixed(3)})`; g.lineWidth = .6;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l * .4); g.stroke();
    }
    for (let i = 0; i < 40; i++) { g.fillStyle = `rgba(255,240,220,${(.03 + hash(i + 300) * .05).toFixed(3)})`; g.fillRect(hash(i + 200) * rx * 2, hash(i + 250) * ry * 2, 1, 1); }
    g.restore();
    glass = s;
  }

  function buildPlate() {
    const { rx, ry, r, pl, lip } = G, m = r * .14;                 // m: margin for the drop shadow
    const w = pl.hw * 2, h = pl.top + pl.bot;
    const [s, g] = layer(w + m * 2, h + m * 2);
    g.translate(m, m);
    const cx = pl.hw, cy = pl.top, rad = r * .1, metal = Pal.bezel;
    // drop shadow + base metal
    g.save(); g.shadowColor = 'rgba(0,0,0,.75)'; g.shadowBlur = m * .9; g.shadowOffsetY = m * .25;
    roundRect(g, 0, 0, w, h, rad); g.fillStyle = rgba(metal, 1); g.fill(); g.restore();
    roundRect(g, 0, 0, w, h, rad); g.save(); g.clip();
    const lg = g.createLinearGradient(0, 0, 0, h);
    lg.addColorStop(0, rgba(mix(metal, WHITE, .10), 1)); lg.addColorStop(.45, rgba(metal, 1)); lg.addColorStop(1, rgba(mix(metal, BLACK, .45), 1));
    g.fillStyle = lg; g.fillRect(0, 0, w, h);
    // oxidation + olive drab paint scars + rust blooms
    const olive = [74, 78, 44], rust = [112, 54, 24], brass = [176, 138, 74];
    for (let i = 0; i < 26; i++) {
      const x = hash(i + 501) * w, y = hash(i + 601) * h, rr = (.06 + hash(i + 701) * .22) * r;
      const c = i % 3 === 0 ? rust : olive, a = .10 + hash(i + 801) * .18;
      const gr = g.createRadialGradient(x, y, 0, x, y, rr); gr.addColorStop(0, rgba(c, a)); gr.addColorStop(1, rgba(c, 0));
      g.fillStyle = gr; g.fillRect(x - rr, y - rr, rr * 2, rr * 2);
    }
    // brushed grain
    for (let y = 0; y < h; y += 2) { g.fillStyle = `rgba(${hash(y) > .5 ? '255,235,205' : '0,0,0'},${(.015 + hash(y + .5) * .03).toFixed(3)})`; g.fillRect(0, y, w, 1); }
    // scratches: bright gouges through the paint, a few deep ones
    g.lineCap = 'round';
    for (let i = 0; i < 90; i++) {
      const x = hash(i + 900) * w, y = hash(i + 1e3) * h, l = (6 + hash(i + 1100) * (i < 8 ? 120 : 34)) * (r / 100), a = (hash(i + 1200) - .5) * 1.4 + (i % 2 ? 0 : Math.PI / 2 * hash(i));
      const deep = i < 8;
      g.strokeStyle = deep ? `rgba(${brass},.32)` : `rgba(255,236,200,${(.04 + hash(i + 1300) * .10).toFixed(3)})`; g.lineWidth = deep ? 1.2 : .7;
      g.beginPath(); g.moveTo(x, y); g.quadraticCurveTo(x + Math.cos(a) * l * .5 + 3, y + Math.sin(a) * l * .5, x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke();
      if (deep) { g.strokeStyle = 'rgba(0,0,0,.45)'; g.lineWidth = .8; g.beginPath(); g.moveTo(x, y + 1); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l + 1); g.stroke(); }
    }
    // pits / shrapnel dings
    for (let i = 0; i < 30; i++) {
      const x = hash(i + 1500) * w, y = hash(i + 1600) * h, rr = (.6 + hash(i + 1700) * 2.2) * (r / 100);
      g.fillStyle = 'rgba(0,0,0,.55)'; g.beginPath(); g.arc(x, y, rr, 0, TAU); g.fill();
      g.fillStyle = 'rgba(255,230,190,.12)'; g.beginPath(); g.arc(x - rr * .4, y - rr * .4, rr * .5, 0, TAU); g.fill();
    }
    g.restore();
    // worn edge: paint rubbed through to brass along the rim
    roundRect(g, 1, 1, w - 2, h - 2, rad);
    g.setLineDash([r * .3, r * .08, r * .12, r * .2]); g.strokeStyle = rgba(brass, .38); g.lineWidth = 1.4; g.stroke(); g.setLineDash([]);
    roundRect(g, .5, .5, w - 1, h - 1, rad); g.strokeStyle = 'rgba(0,0,0,.8)'; g.lineWidth = 1; g.stroke();
    // inner stamped panel line
    roundRect(g, r * .1, r * .1, w - r * .2, h - r * .2, rad * .6); g.strokeStyle = 'rgba(0,0,0,.45)'; g.lineWidth = 1; g.stroke();
    roundRect(g, r * .1 + 1, r * .1 + 1, w - r * .2, h - r * .2, rad * .6); g.strokeStyle = 'rgba(255,230,190,.06)'; g.stroke();
    // cut the tube window
    g.save(); g.globalCompositeOperation = 'destination-out'; g.beginPath(); g.ellipse(cx, cy, rx, ry, 0, 0, TAU); g.fill(); g.restore();
    // recessed dark-glass bezel lip around the window
    const lw = lip * 2.2, bg = g.createLinearGradient(0, cy - ry - lw, 0, cy + ry + lw);
    bg.addColorStop(0, 'rgba(0,0,0,.92)'); bg.addColorStop(.5, rgba(mix(metal, BLACK, .75), 1)); bg.addColorStop(1, rgba(mix(metal, WHITE, .12), 1));
    g.strokeStyle = bg; g.lineWidth = lw; g.beginPath(); g.ellipse(cx, cy, rx + lw / 2, ry + lw / 2, 0, 0, TAU); g.stroke();
    g.strokeStyle = 'rgba(0,0,0,.9)'; g.lineWidth = 1.5; g.beginPath(); g.ellipse(cx, cy, rx + .5, ry + .5, 0, 0, TAU); g.stroke();
    g.strokeStyle = rgba(brass, .30); g.lineWidth = 1; g.beginPath(); g.ellipse(cx, cy, rx + lw + .5, ry + lw + .5, 0, Math.PI * 1.05, Math.PI * 1.95); g.stroke();
    // screws — four corners plus two flanking the window, each turned its own way, one sheared
    const screw = (x, y, sr, k) => {
      const gr = g.createRadialGradient(x - sr * .35, y - sr * .35, 0, x, y, sr);
      gr.addColorStop(0, 'rgba(232,206,160,1)'); gr.addColorStop(.45, rgba(brass, 1)); gr.addColorStop(1, 'rgba(46,34,20,1)');
      g.fillStyle = 'rgba(0,0,0,.7)'; g.beginPath(); g.arc(x + 1, y + 1.5, sr * 1.15, 0, TAU); g.fill();
      g.fillStyle = gr; g.beginPath(); g.arc(x, y, sr, 0, TAU); g.fill();
      const rr = g.createRadialGradient(x, y, sr * .6, x, y, sr * 1.7); rr.addColorStop(0, rgba(rust, .5)); rr.addColorStop(1, rgba(rust, 0));
      g.fillStyle = rr; g.beginPath(); g.arc(x, y, sr * 1.7, 0, TAU); g.fill();
      if (k === 5) { g.fillStyle = 'rgba(10,8,6,.9)'; g.beginPath(); g.arc(x, y, sr * .55, 0, TAU); g.fill(); return; }   // sheared head
      const a = hash(k * 13 + 3) * Math.PI; g.strokeStyle = 'rgba(20,14,8,.95)'; g.lineWidth = Math.max(1, sr * .28);
      g.beginPath(); g.moveTo(x - Math.cos(a) * sr * .75, y - Math.sin(a) * sr * .75); g.lineTo(x + Math.cos(a) * sr * .75, y + Math.sin(a) * sr * .75); g.stroke();
    };
    const sr = Math.max(3, r * .055), ins = r * .16;
    screw(ins, ins, sr, 1); screw(w - ins, ins, sr, 2); screw(ins, h - ins, sr, 3); screw(w - ins, h - ins, sr, 4);
    screw(ins * .9, cy, sr * .8, 5); screw(w - ins * .9, cy, sr * .8, 6);
    // stamped legend under the tube
    const ly = cy + ry + (pl.bot - ry) * .62;
    g.textBaseline = 'middle'; g.textAlign = 'center';
    g.font = `700 ${Math.max(9, r * .13) | 0}px "Inter Tight", "Segoe UI", sans-serif`;
    const word = 'O R A';
    g.fillStyle = 'rgba(255,230,190,.10)'; g.fillText(word, cx, ly + 1);
    g.fillStyle = 'rgba(0,0,0,.72)'; g.fillText(word, cx, ly);
    g.font = `500 ${Math.max(7, r * .062) | 0}px "IBM Plex Mono", Consolas, monospace`;
    g.fillStyle = 'rgba(0,0,0,.6)'; g.fillText('PHOSPHOR TUBE  ·  TYPE 7  ·  MK II', cx, ly + r * .12);
    g.fillStyle = rgba(olive, .9); g.textAlign = 'left'; g.font = `700 ${Math.max(8, r * .1) | 0}px "IBM Plex Mono", monospace`;
    g.fillText('07', r * .3, cy - ry * .82);
    plate = { s, x: G.px - m, y: G.py - m, w: w + m * 2, h: h + m * 2, lampX: G.px + cx + pl.hw * .62, lampY: G.py + ly };
  }

  function rebuild() {
    if (!Pal.bg || !C.r) return;
    if (!noise.length) buildNoise();
    try { dpr = Math.min(2, Math.max(1, (ctx.getTransform && ctx.getTransform().a) || 1)); } catch (_) { dpr = 1; }
    buildGeo(); buildSprites(); buildFace(); buildGlass(); buildPlate();
    pats.length = 0; for (const n of noise) pats.push(ctx.createPattern(n, 'repeat'));
    haze = ctx.createRadialGradient(G.cx, G.cy, 0, G.cx, G.cy, G.r * 3.2);
    haze.addColorStop(0, rgba(Pal.glow, 1)); haze.addColorStop(.5, rgba(Pal.glow, .25)); haze.addColorStop(1, rgba(Pal.glow, 0));
    dirty = false;
  }

  function tracePath(arr, ox, oy, span) {
    ctx.beginPath();
    for (let j = 0; j < NP; j++) { const x = ox - span + span * 2 * j / (NP - 1), y = oy + arr[j]; if (j) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
    ctx.stroke();
  }

  const api = {
    resize(w, h, cx, cy, r) { W = w; H = h; C = { x: cx, y: cy, r: Math.max(40, r) }; dirty = true; },
    setColors(map) {
      for (const [k, , d] of meta.colors) Pal[k] = hex2(/^#[0-9a-f]{6}$/i.test(map[k] || '') ? map[k] : d);
      bgHex = /^#[0-9a-f]{6}$/i.test(map.bg || '') ? map.bg : '#080605';
      dirty = true;
    },
    setLevels(o) {
      if (o.glowK != null) K.glow = o.glowK / 100;
      if (o.smooth != null) K.smooth = o.smooth / 1000;
      if (o.size != null && o.size / 100 !== K.size) { K.size = o.size / 100; dirty = true; }
      if (o.dof != null) K.grit = o.dof / 100;
    },
    setMode(m) { if (meta.modes.some(([id]) => id === m)) mode = m; },
    setState(s) { state = s; },
    setListening(on) { listenOn = !!on; },          // stage.js maps listening→idle for state; this is the side channel
    draw(t, dt, sig) {
      if (dirty) rebuild();
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
      ctx.fillStyle = bgHex; ctx.fillRect(0, 0, W, H);
      if (!G || !plate) return;
      const E = sig.a || 0, B = sig.bands;
      const isThink = state === 'thinking' || state === 'painting';
      think = follow(think, isThink ? 1 : 0, dt, .35, .7);
      listen = follow(listen, (listenOn || state === 'listening') && state !== 'speaking' ? 1 : 0, dt, .25, .6);
      sleep = follow(sleep, state === 'sleeping' ? 1 : 0, dt, 1.2, .4);
      speak = follow(speak, state === 'speaking' || E > .04 ? 1 : 0, dt, .08, .9);
      e = follow(e, E, dt, .05, K.smooth); eSlow = follow(eSlow, E, dt, .3, K.smooth * 2.4);
      for (let i = 0; i < 12; i++) be[i] = follow(be[i], B ? B[i] || 0 : 0, dt, .045, K.smooth * .8);
      const dim = 1 - .7 * sleep;
      const { rx, ry, r } = G, cy = G.cy;
      // analog misbehaviour: rare horizontal tear, mains flicker
      if (t > jUntil) { jx = 0; if (Math.random() < dt * (.05 + .35 * K.grit)) { jUntil = t + .05 + Math.random() * .08; jx = (Math.random() - .5) * (1.5 + 4 * K.grit); } }
      const cx = G.cx + jx;
      const hum = .9 + .05 * Math.sin(t * 1.7) + .02 * Math.sin(t * 61.3) + .025 * (Math.random() - .5) * (.5 + K.grit);

      // warm room spill around the set
      ctx.globalAlpha = clamp01((.06 + .16 * eSlow + .05 * think + .05 * listen) * K.glow * dim);
      ctx.fillStyle = haze; ctx.fillRect(G.cx - r * 3.2, cy - r * 3.2, r * 6.4, r * 6.4);
      ctx.globalAlpha = 1;

      // ---- inside the tube ----
      ctx.save(); ctx.beginPath(); ctx.ellipse(G.cx, cy, rx, ry, 0, 0, TAU); ctx.clip();
      ctx.drawImage(face, G.cx - rx, cy - ry, rx * 2, ry * 2);
      ctx.globalCompositeOperation = 'lighter';
      const dx = (Math.sin(t * .21) * .05 + Math.sin(t * .53) * .015) * r, dy = (Math.cos(t * .17) * .035 + Math.sin(t * .41) * .01) * r;
      const sx = cx + dx * (1 - .6 * speak), sy = cy + dy * (1 - .6 * speak);
      const sr = G.sr * (1 + .08 * e + .03 * listen + .018 * Math.sin(t * .9));
      // bloom
      ctx.globalAlpha = clamp01((.32 + .5 * e + .22 * listen + .08 * think) * K.glow * dim * hum);
      const hr = sr * (2.3 + .5 * e + .3 * listen); ctx.drawImage(halo, sx - hr, sy - hr, hr * 2, hr * 2);
      // the phosphor sphere (a touch oval, like the glass curve stretches it)
      ctx.globalAlpha = clamp01((.5 + .42 * e + .12 * listen) * dim * hum);
      ctx.drawImage(sphere, sx - sr * 1.05, sy - sr * .97, sr * 2.1, sr * 1.94);
      // latitude glow bands across the sphere: voice energy under the glass
      ctx.strokeStyle = css.hot;
      for (let i = 0; i < 12; i++) {
        const lat = -1 + (i + .5) / 6, w = Math.sqrt(Math.max(0, 1 - lat * lat)) * sr;
        const en = mode === 'scope' ? be[11 - i] : e * (.55 + .45 * Math.sin(i * 1.7 + t * 2.2));
        const a = (en * .75 + .03 * (1 - sleep)) * dim; if (a < .025 || w < 2) continue;
        ctx.globalAlpha = clamp01(a); ctx.lineWidth = .8 + en * 2.2;
        ctx.beginPath(); ctx.ellipse(sx, sy + lat * sr * .9, w, w * .16 + 1, 0, 0, Math.PI); ctx.stroke();
      }
      // listening: rings ripple out over the surface
      if (listen > .02) {
        ctx.strokeStyle = css.tint; ctx.lineWidth = 1.2;
        for (let k = 0; k < 3; k++) { const ph = (t * .55 + k / 3) % 1, rr = sr * (1 + ph * .85);
          ctx.globalAlpha = clamp01((1 - ph) * .35 * listen * dim); ctx.beginPath(); ctx.ellipse(sx, sy, rr * 1.05, rr * .97, 0, 0, TAU); ctx.stroke(); }
      }
      // scope trace with phosphor persistence
      const amp = ry * .5;
      for (let j = 0; j < NP; j++) {
        const u = j / (NP - 1), x = u * 2 - 1, env = 1 - x * x;
        let v;
        if (mode === 'scope') { v = 0; for (let k = 0; k < 12; k += 1) v += be[k] * Math.sin(u * TAU * (1.4 + k * 1.3) + t * (2.6 + k * 1.6) + k) / (1 + k * .12); v *= .42; }
        else v = e * (Math.sin(u * TAU * 3 + t * 6.5) * .62 + Math.sin(u * TAU * 7.3 - t * 10.4) * .3 + Math.sin(u * TAU * 13.1 + t * 17) * .14);
        v += (hash(j + (t * 30 | 0) * 97) - .5) * .018 * (1 + 2 * think);      // trace noise
        cur[j] = v * env * amp;
      }
      gAcc += dt; if (gAcc > .05) { gAcc = 0; ghost[gIdx].set(cur); gIdx = (gIdx + 1) % GH; }
      const span = rx * .92, base = (.10 + .7 * speak) * dim;
      ctx.strokeStyle = css.phos;
      for (let k = 1; k <= GH; k++) {                                   // oldest → newest ghosts
        const arr = ghost[(gIdx + k - 1) % GH]; ctx.globalAlpha = clamp01(base * .09 * k / GH * (1 + e)); ctx.lineWidth = 2.5; tracePath(arr, cx, sy, span);
      }
      ctx.globalAlpha = clamp01(base * (.18 + .25 * e)); ctx.lineWidth = 5; tracePath(cur, cx, sy, span);
      ctx.strokeStyle = css.hot; ctx.globalAlpha = clamp01(base * (.55 + .45 * e)); ctx.lineWidth = 1.3; tracePath(cur, cx, sy, span);
      // thinking: a soft horizontal sweep searching down the screen
      if (think > .02) {
        const yy = cy - ry + ((t * .42) % 1) * ry * 2.2 - ry * .1;
        ctx.globalAlpha = clamp01(.38 * think * dim); ctx.drawImage(sweep, cx - rx, yy - ry * .16, rx * 2, ry * .32);
      }
      ctx.globalCompositeOperation = 'source-over';
      // slow rolling hum bar (mains beat)
      const ry2 = cy - ry + ((t * .06) % 1) * ry * 2.6 - ry * .3;
      ctx.globalAlpha = .12 + .06 * K.grit; ctx.drawImage(roll, G.cx - rx, ry2 - ry * .25, rx * 2, ry * .5);
      // grain
      if (pats.length) {
        ctx.globalAlpha = clamp01((.035 + .09 * think + .05 * K.grit) * (.6 + .4 * dim));
        ctx.globalCompositeOperation = 'overlay';
        const p = pats[(t * 24 | 0) % pats.length], ox = (hash(t * 24 | 0) * 96) | 0, oy = (hash((t * 24 | 0) + 5) * 96) | 0;
        ctx.translate(ox, oy); ctx.fillStyle = p; ctx.fillRect(G.cx - rx - ox, cy - ry - oy, rx * 2, ry * 2);
      }
      ctx.restore();
      ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
      // glass, then the battered plate on top
      ctx.drawImage(glass, G.cx - rx, cy - ry, rx * 2, ry * 2);
      ctx.drawImage(plate.s, plate.x, plate.y, plate.w, plate.h);
      // pilot lamp beside the legend
      const lamp = clamp01((.18 + .8 * Math.max(e * 1.4, think * (.5 + .5 * Math.sin(t * 5)), listen * .7)) * (sleep > .5 ? .35 : 1));
      const lr = r * .045;
      ctx.fillStyle = 'rgba(0,0,0,.85)'; ctx.beginPath(); ctx.arc(plate.lampX, plate.lampY, lr * 1.6, 0, TAU); ctx.fill();
      ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = lamp;
      ctx.drawImage(lampS, plate.lampX - lr * 3, plate.lampY - lr * 3, lr * 6, lr * 6);
      ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
    },
  };
  return api;
}
