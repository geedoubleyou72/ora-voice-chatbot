// ORA — Orb renderer (ported from "ORA — direction probes · A5", direction 2 · Orb).
// A rotating 900-point light sphere, a soft accent glow behind it and a tilted
// orbit ring. Driven by caller-supplied voice signal; caller owns the frame loop.

export const meta = {
  id: 'orb', label: 'Orb',
  modes: [],
  colors: [
    ['bg', 'Background', '#05060a'],
    ['accent', 'Light', '#ffb36b'],
  ],
  defaults: { glowK: 70, react: 100, smooth: 380, size: 100, dof: 45 },
  presets: {},
};

const N = 900;            // points on the sphere (mockup value)
const NB = 12;            // signal bands
const SPRITE_LEVELS = 6;  // depth-of-field blur steps
const SPRITE_PX = 32;
const TAU = Math.PI * 2;

// state → [brightness, rotation speed, signal weight, idle breath, think wave]
const STATES = {
  idle:      [0.80, 1.0, 0.45, 1.0, 0.0],
  listening: [1.00, 1.0, 1.00, 0.4, 0.0],
  thinking:  [0.90, 1.8, 0.30, 0.3, 1.0],
  painting:  [0.90, 1.8, 0.30, 0.3, 1.0],
  speaking:  [1.00, 1.0, 1.00, 0.2, 0.0],
  sleeping:  [0.22, 0.3, 0.10, 0.6, 0.0],
};

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hexRgb(h) {
  h = String(h || '').replace('#', '');
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  const n = parseInt(h.slice(0, 6), 16);
  return Number.isFinite(n) ? [(n >> 16) & 255, (n >> 8) & 255, n & 255] : [255, 179, 107];
}

function defaultMakeCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
}

export function create(ctx, makeCanvas) {
  const mk = makeCanvas || defaultMakeCanvas;

  // --- static geometry: uniform points on a unit sphere (seeded, so it's stable) ---
  const rnd = mulberry32(0x0a5a);
  const px = new Float32Array(N), py = new Float32Array(N), pz = new Float32Array(N);
  const ph1 = new Float32Array(N), ph2 = new Float32Array(N);
  const pb = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const u = rnd() * 2 - 1, th = rnd() * TAU, s = Math.sqrt(1 - u * u), n = rnd();
    px[i] = s * Math.cos(th); py[i] = u; pz[i] = s * Math.sin(th);
    ph1[i] = n * 40; ph2[i] = n * 9;
    // band by latitude: bottom of sphere = low pitch, top = high pitch
    pb[i] = Math.min(NB - 1, ((1 - u) * 0.5 * NB) | 0);
  }

  // --- config ---
  const colors = {};
  for (const [k, , d] of meta.colors) colors[k] = d;
  const lv = { ...meta.defaults };
  let W = 1, H = 1, CX = 0.5, CY = 0.5, R0 = 100;

  // --- cached sprites ---
  let glowSprite = null;
  const dots = new Array(SPRITE_LEVELS);

  function buildSprites() {
    const [r, g, b] = hexRgb(colors.accent);
    // glow: accent at full alpha fading linearly to 0 (globalAlpha supplies the mockup's .10+a*.12)
    const GS = 256;
    glowSprite = mk(GS, GS);
    const gx = glowSprite.getContext('2d');
    gx.clearRect(0, 0, GS, GS);
    const gg = gx.createRadialGradient(GS / 2, GS / 2, 0, GS / 2, GS / 2, GS / 2);
    gg.addColorStop(0, `rgba(${r},${g},${b},1)`);
    gg.addColorStop(1, `rgba(${r},${g},${b},0)`);
    gx.fillStyle = gg; gx.fillRect(0, 0, GS, GS);
    // dots: level 0 = crisp disc, higher = softer (out-of-focus) discs
    for (let L = 0; L < SPRITE_LEVELS; L++) {
      const c = dots[L] || mk(SPRITE_PX, SPRITE_PX);
      const x = c.getContext('2d');
      x.clearRect(0, 0, SPRITE_PX, SPRITE_PX);
      const h = SPRITE_PX / 2;
      const core = Math.max(0, 0.78 - L * 0.15);
      const dg = x.createRadialGradient(h, h, 0, h, h, h);
      dg.addColorStop(0, `rgba(${r},${g},${b},1)`);
      dg.addColorStop(core, `rgba(${r},${g},${b},${(1 - L * 0.12).toFixed(3)})`);
      dg.addColorStop(1, `rgba(${r},${g},${b},0)`);
      x.fillStyle = dg; x.fillRect(0, 0, SPRITE_PX, SPRITE_PX);
      dots[L] = c;
    }
  }
  buildSprites();

  // --- dynamic state ---
  let env = 0;
  const bandEnv = new Float32Array(NB);
  let rot = 0;
  let stateId = 'idle';
  const sp = STATES.idle.slice();  // eased state params

  return {
    resize(w, h, cx, cy, r) {
      W = Math.max(1, w); H = Math.max(1, h);
      CX = cx; CY = cy; R0 = Math.max(1, r);
    },
    setColors(map) {
      if (!map) return;
      let changed = false;
      for (const k in map) if (k in colors && map[k] && colors[k] !== map[k]) { colors[k] = map[k]; changed = true; }
      if (changed) buildSprites();
    },
    setLevels(obj) {
      if (!obj) return;
      for (const k in obj) if (k in lv && Number.isFinite(+obj[k])) lv[k] = +obj[k];
    },
    setMode() {},
    setState(s) { if (STATES[s]) stateId = s; },

    draw(t, dt, sig) {
      dt = Math.min(0.05, Math.max(0, dt || 0));

      // ease state params (~0.4 s)
      const tgt = STATES[stateId], ke = 1 - Math.exp(-dt / 0.4);
      for (let i = 0; i < 5; i++) sp[i] += (tgt[i] - sp[i]) * ke;
      const [bright, rotK, sigW, breathK, waveK] = sp;

      // envelope: fast attack (30 ms), release from smooth level
      const kA = 1 - Math.exp(-dt / 0.03);
      const kR = 1 - Math.exp(-dt / Math.max(0.05, lv.smooth / 1000));
      const aIn = Math.min(1, Math.max(0, (sig && sig.a) || 0));
      env += (aIn - env) * (aIn > env ? kA : kR);
      const bands = sig && sig.bands;
      const bandGain = lv.react / 100;
      for (let b = 0; b < NB; b++) {
        const v = bands ? Math.min(1, Math.max(0, bands[b] * bandGain)) : env;
        bandEnv[b] += (v - bandEnv[b]) * (v > bandEnv[b] ? kA : kR);
      }

      const a = env * sigW;
      const breath = 0.5 + 0.5 * Math.sin(t * 1.1);
      const R = R0 * (lv.size / 100) * (1 + a * 0.12 + breathK * 0.015 * breath);
      const cx = CX, cy = CY;

      // background
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      ctx.fillStyle = colors.bg;
      ctx.fillRect(0, 0, W, H);

      // glow (mockup: radial accent .10+a*.12 → 0 at R*1.9)
      const gA = (0.10 + a * 0.12 + breathK * 0.02 * breath) * (lv.glowK / 100) * bright;
      if (gA > 0.002) {
        const gr = R * 1.9;
        ctx.globalAlpha = Math.min(1, gA);
        ctx.drawImage(glowSprite, cx - gr, cy - gr, gr * 2, gr * 2);
      }

      // sphere points
      rot += dt * 0.25 * rotK;
      const cY = Math.cos(rot), sY = Math.sin(rot), rx = 0.35, cX = Math.cos(rx), sX = Math.sin(rx);
      const dofK = lv.dof / 100;
      const t8 = t * 8, t2 = t * 2, t3 = t * 3;
      for (let i = 0; i < N; i++) {
        const ba = bandEnv[pb[i]] * sigW;
        let d = 1 + (a * 0.6 + ba * 0.4) * 0.22 * Math.sin(ph1[i] + t8) + 0.04 * Math.sin(t2 + ph2[i]);
        if (waveK > 0.01) d += waveK * 0.05 * Math.sin(py[i] * 6 - t3);
        const x = px[i] * d, y = py[i] * d, z = pz[i] * d;
        const X = x * cY + z * sY;
        let Z = -x * sY + z * cY;
        const Y = y * cX - Z * sX;
        Z = y * sX + Z * cX;
        const k = Math.min(1, Math.max(0, (Z + 1.6) / 2.6));   // 0 back … 1 front
        // depth of field: back points go soft and spread their light
        const blur = dofK * (1 - k);
        const L = Math.min(SPRITE_LEVELS - 1, (blur * SPRITE_LEVELS) | 0);
        const s = (1 + k * 1.6) * 1.5 * (1 + blur * 2.2);
        ctx.globalAlpha = (0.15 + 0.75 * k) * bright / (1 + blur * 1.6);
        ctx.drawImage(dots[L], cx + X * R - s / 2, cy + Y * R - s / 2, s, s);
      }

      // orbit ring
      ctx.globalAlpha = 0.25 * bright;
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.ellipse(cx, cy, R * 1.35, R * 0.28, 0, 0, TAU);
      ctx.stroke();
      ctx.globalAlpha = 1;
    },
  };
}
