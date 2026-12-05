// ORA Point Saturn — ported from mockup "ORA Point Saturn · A5 round 5".
// A 3D Saturn of ~3.7k individual points of light: Fibonacci-lattice planet + ordered ring rows
// (Cassini gap), sunlit from the upper left with the planet's shadow across the rings,
// perspective + depth of field, slow auto-orbit, drag to orbit.
// Resonance modes: Sync (one voice), Individual (per-point pitch bands, own decay),
// Cascade (sound travels outward point to point). No DOM, no rAF: the caller drives draw().

export const meta = {
  id: 'saturn', label: 'Point Saturn',
  modes: [['sync', 'Sync'], ['individual', 'Individual'], ['cascade', 'Cascade']],
  colors: [
    ['bg', 'Background', '#05060a'], ['stars', 'Stars', '#e9eef6'], ['core', 'Planet points', '#ffd7a6'],
    ['ring1', 'Ring · inner', '#ffe9cc'], ['ring2', 'Ring · outer', '#c9884f'], ['glow', 'Haze', '#ffb36b'],
  ],
  defaults: { glowK: 70, react: 100, smooth: 380, size: 100, dof: 45 },
  presets: {
    Amber:     { core: '#ffd7a6', ring1: '#ffe9cc', ring2: '#c9884f', glow: '#ffb36b' },
    Moonlight: { core: '#e9eef6', ring1: '#ffffff', ring2: '#8d9bb0', glow: '#b9c6d8' },
    Dusk:      { core: '#ffd7a8', ring1: '#c8ece8', ring2: '#4f9a95', glow: '#ffb36b' },
    Sage:      { core: '#eaf2df', ring1: '#e3efd2', ring2: '#7f9a6a', glow: '#b9cf9a' },
    Rose:      { core: '#ffe1d6', ring1: '#ffeae2', ring2: '#c97a6b', glow: '#e9a294' },
  },
};

const HOT = 4, RB = 6;
const hex2 = (h) => { h = String(h || '#000000').replace('#', ''); return [parseInt(h.slice(0, 2), 16) || 0, parseInt(h.slice(2, 4), 16) || 0, parseInt(h.slice(4, 6), 16) || 0]; };
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t | 0, a[1] + (b[1] - a[1]) * t | 0, a[2] + (b[2] - a[2]) * t | 0];
const hash = (i) => { const x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const follow = (v, target, dt, up, down) => v + (target - v) * (1 - Math.exp(-dt / (target > v ? up : down)));

function defaultCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
}

// geometry is shared by every instance (built once)
let PTS = null;
function points() {
  if (PTS) return PTS;
  const pts = [], N_S = 1000, GA = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N_S; i++) {
    const y = 1 - 2 * (i + .5) / N_S, r = Math.sqrt(1 - y * y), th = i * GA;
    pts.push({ ring: 0, x0: Math.cos(th) * r, y0: y, z0: Math.sin(th) * r, band: Math.min(11, (y + 1) / 2 * 12 | 0), h: hash(i), e: 0 });
  }
  let id = N_S;
  for (let r = 1.42; r <= 2.6; r += .068) {
    if (r > 1.93 && r < 2.04) continue;                       // Cassini gap
    const n = Math.round(2 * Math.PI * r * 15), w = .11 / Math.pow(r, 1.5), off = hash(id) * 6.28;
    for (let k = 0; k < n; k++) {
      pts.push({ ring: 1, r, a0: off + k / n * Math.PI * 2, w, band: Math.min(11, (r - 1.42) / 1.18 * 12 | 0),
                 rb: Math.min(RB - 1, (r - 1.42) / 1.18 * RB | 0), h: hash(id++), e: 0 });
    }
  }
  PTS = pts;
  return pts;
}

export function create(ctx, makeCanvas = defaultCanvas) {
  const pts = points().map((p) => ({ ...p }));                 // per-instance energy
  const stars = []; for (let i = 0; i < 160; i++) stars.push({ x: hash(i + 9e3), y: hash(i + 7e3), a: .08 + hash(i + 5e3) * .28, s: hash(i + 3e3) < .1 ? 1.5 : 1 });
  const L = (() => { const v = [-.62, .48, .62], m = Math.hypot(...v); return v.map((x) => x / m); })();
  const SRC = [.15, .25, .96];
  const Pal = {}; let bgHex = '#05060a';
  const K = { glow: .7, smooth: .38, size: 1, dof: .45 };
  let W = 0, H = 0, C = { x: 0, y: 0, r: 100 }, mode = 'sync', state = 'idle';
  let yaw = -.5, pitch = .38, dragAt = -9;
  let sprCore = [], sprRing = [];
  let haze = null;                                            // O4 #29: glow gradient, rebuilt on resize / colours only

  function sprite(c) {
    const s = makeCanvas(48, 48), g = s.getContext('2d'), gr = g.createRadialGradient(24, 24, 0, 24, 24, 24);
    gr.addColorStop(0, rgba(mix(c, [255, 255, 255], .35), 1)); gr.addColorStop(.18, rgba(c, .9));
    gr.addColorStop(.45, rgba(c, .22)); gr.addColorStop(1, rgba(c, 0));
    g.fillStyle = gr; g.fillRect(0, 0, 48, 48); return s;
  }
  function buildSprites() {
    const Wt = [255, 250, 242]; sprCore = []; sprRing = [];
    for (let h = 0; h < HOT; h++) sprCore.push(sprite(mix(Pal.core, Wt, h / (HOT - 1) * .6)));
    for (let r = 0; r < RB; r++) {
      const row = [], base = mix(Pal.ring1, Pal.ring2, r / (RB - 1));
      for (let h = 0; h < HOT; h++) row.push(sprite(mix(base, Wt, h / (HOT - 1) * .55)));
      sprRing.push(row);
    }
  }

  const api = {
    resize(w, h, cx, cy, r) { W = w; H = h; C = { x: cx, y: cy, r: Math.max(40, r) }; haze = null; },
    setColors(map) {
      for (const [k, , d] of meta.colors) Pal[k] = hex2(map[k] || d);
      bgHex = map.bg || '#05060a';
      buildSprites();
      // O4 #29: star colours as strings once per palette, not 160 template strings a frame
      for (const st of stars) { st.css = rgba(Pal.stars, st.a); st.cssDim = rgba(Pal.stars, st.a * .25); }
      haze = null;
    },
    setLevels(o) {
      if (o.glowK != null) K.glow = o.glowK / 100;
      if (o.smooth != null) K.smooth = o.smooth / 1000;
      if (o.size != null) K.size = o.size / 100;
      if (o.dof != null) K.dof = o.dof / 100;
    },
    setMode(m) { if (meta.modes.some(([id]) => id === m)) mode = m; },
    setState(s) { state = s; },
    pointer(dx, dy) {                                          // drag to orbit (CSS px deltas)
      yaw += dx * .006; pitch = Math.max(.05, Math.min(1.1, pitch + dy * .004)); dragAt = performance.now() / 1000;
    },
    draw(t, dt, sig) {
      const E = sig.a, B = sig.bands, think = state === 'thinking' || state === 'painting';
      const dim = state === 'sleeping' ? .25 : 1;
      ctx.fillStyle = bgHex; ctx.fillRect(0, 0, W, H);
      for (const s of stars) { ctx.fillStyle = (dim < 1 ? s.cssDim : s.css) || rgba(Pal.stars, s.a * dim); ctx.fillRect(s.x * W, s.y * H, s.s, s.s); }
      const S = C.r, dcam = 6.5;
      if (t - dragAt > 2) yaw += dt * .025;
      const spin = t * .06, cs = Math.cos(spin), ss = Math.sin(spin), cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      if (!haze) { haze = ctx.createRadialGradient(C.x, C.y, 0, C.x, C.y, S * 3.4); haze.addColorStop(0, rgba(Pal.glow, 1)); haze.addColorStop(1, rgba(Pal.glow, 0)); }
      ctx.globalAlpha = Math.max(0, Math.min(1, (.07 + .10 * E) * K.glow * dim));     // same picture: alpha is linear
      ctx.fillStyle = haze; ctx.fillRect(C.x - S * 3.4, C.y - S * 3.4, S * 6.8, S * 6.8);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'lighter';
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i]; let x, y, z, base;
        if (!p.ring) { x = p.x0 * cs + p.z0 * ss; y = p.y0; z = -p.x0 * ss + p.z0 * cs; const lam = Math.max(0, x * L[0] + y * L[1] + z * L[2]); base = .07 + .36 * lam; }
        else {
          const a = p.a0 + p.w * t; x = Math.cos(a) * p.r; y = 0; z = Math.sin(a) * p.r;
          const pl = x * L[0] + z * L[2]; const px = x - pl * L[0], py = -pl * L[1], pz = z - pl * L[2];
          const sh = pl < 0 && Math.hypot(px, py, pz) < 1; base = (.09 + .2 * (1 - (p.r - 1.42) / 1.4)) * (sh ? .22 : 1);
        }
        let tgt;
        if (mode === 'sync') tgt = E;
        else if (mode === 'individual') tgt = B[p.band] * (.75 + .5 * p.h);
        else { const d = Math.hypot(x - SRC[0], y - SRC[1], z - SRC[2]); tgt = sig.hist(d / 1.7) * (1 / (1 + d * .22)) * 1.25; }
        if (think) { const ang = Math.atan2(z, x); const dd = ((ang - t * .9) % (Math.PI * 2) + Math.PI * 3) % (Math.PI * 2) - Math.PI; tgt = Math.max(tgt, .35 * Math.exp(-dd * dd * 6)); }
        p.e = follow(p.e, tgt, dt, .045, K.smooth * (mode === 'individual' ? (.6 + .8 * p.h) : 1));
        let e = p.e; if (mode === 'individual') e *= .85 + .15 * Math.sin(t * (3 + p.h * 4) + p.h * 40);
        const x1 = x * cy + z * sy, z1 = -x * sy + z * cy, y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp, k = dcam / (dcam - z2);
        const X = C.x + x1 * k * S, Y = C.y - y2 * k * S;
        let al = (base + e * .8) * dim;
        if (z2 < 0) { if (!p.ring) al *= .18; else if (Math.hypot(X - C.x, Y - C.y) < S * .98) al *= .1; }
        const blur = Math.abs(z2) / 2.6 * K.dof, sz = (p.ring ? 1.9 : 2.2) * k * K.size * (1 + blur * 1.6) * (1 + e * .35);
        al /= (1 + blur * 1.6);
        if (al < .02) continue;
        const hot = Math.min(HOT - 1, e * HOT * .9 | 0);
        ctx.globalAlpha = Math.min(1, al);
        const spr = p.ring ? sprRing[p.rb][hot] : sprCore[hot]; const d2 = sz * 2.7;
        ctx.drawImage(spr, X - d2 / 2, Y - d2 / 2, d2, d2);
      }
      ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
    },
  };
  return api;
}
