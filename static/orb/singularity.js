// ORA Singularity scene renderer — ported from mockup "ORA Singularity · A5 round 3".
// Three scenes: Gargantua (black hole), Saturn Prime (ring system), Pulsar (magnetar).
// No DOM, no rAF: caller drives draw(). Gradients are pre-built in unit space and placed
// with translate/scale, so no offscreen canvas is needed.

const SCENE_DEFAULTS = {
  garg:   { bg:'#030205', stars:'#ffffff', core:'#ffe9cc', ring1:'#fff3e0', ring2:'#ff7a2e', glow:'#ffa95a', jet:'#a8dcff', shock:'#ffc68a' },
  saturn: { bg:'#04040a', stars:'#dfe6ff', core:'#ffcf8a', ring1:'#f6e7c8', ring2:'#c47c3e', glow:'#ffb36b', jet:'#7cf2c9', shock:'#ffe2b0' },
  pulsar: { bg:'#020309', stars:'#cfe3ff', core:'#dff3ff', ring1:'#ffffff', ring2:'#3a9bff', glow:'#6cc6ff', jet:'#e6f7ff', shock:'#9ad8ff' },
};
const G0 = SCENE_DEFAULTS.garg;

export const meta = {
  id: 'singularity', label: 'Singularity',
  modes: [['garg','Gargantua'],['saturn','Saturn Prime'],['pulsar','Pulsar']],
  colors: [
    ['bg','Background',G0.bg], ['stars','Stars',G0.stars], ['core','Core · horizon',G0.core],
    ['ring1','Ring · inner',G0.ring1], ['ring2','Ring · outer',G0.ring2], ['glow','Glow',G0.glow],
    ['jet','Jets · beams · aurora',G0.jet], ['shock','Shockwaves',G0.shock],
  ],
  // smooth: mockup's per-frame release of .12 @60fps ≈ 130 ms time constant
  defaults: { glowK: 100, react: 140, smooth: 130, size: 100 },
  presets: {
    Solar:   { core:'#ffe9cc', ring1:'#fff3e0', ring2:'#ff7a2e', glow:'#ffa95a', jet:'#a8dcff', shock:'#ffc68a' },
    Ice:     { core:'#e8f8ff', ring1:'#ffffff', ring2:'#3fb8ff', glow:'#7fd4ff', jet:'#e0fbff', shock:'#a6e4ff' },
    Nebula:  { core:'#ffd6f2', ring1:'#ffe9f6', ring2:'#e0469b', glow:'#ff7ac2', jet:'#7cf2c9', shock:'#ffb0dc' },
    Verdant: { core:'#e6ffe9', ring1:'#f2fff0', ring2:'#2fd27a', glow:'#58f0a0', jet:'#ffe27a', shock:'#a9ffcf' },
    Mono:    { core:'#ffffff', ring1:'#ffffff', ring2:'#8a8f99', glow:'#c9ced8', jet:'#ffffff', shock:'#dfe3ea' },
  },
  // Extra (optional): the mockup's per-scene defaults (colours + levels).
  modeDefaults: {
    garg:   { colors: SCENE_DEFAULTS.garg,   levels: { glowK: 100, react: 140 } },
    saturn: { colors: SCENE_DEFAULTS.saturn, levels: { glowK: 100, react: 150 } },
    pulsar: { colors: SCENE_DEFAULTS.pulsar, levels: { glowK: 110, react: 160 } },
  },
};

const TAU = Math.PI * 2;
const LUTN = 64, LUTM = LUTN - 1;
const MODE_ALIAS = { garg:'garg', gargantua:'garg', saturn:'saturn', 'saturn prime':'saturn', pulsar:'pulsar' };
const SPEED = { idle:.35, listening:.6, thinking:2.2, painting:2.2, speaking:1, sleeping:.15 };
const SHOCK_LIFE = 1.6;
const HBINS = 16;

const hexRgb = (h, fb) => {
  if (typeof h !== 'string') return fb;
  let s = h.trim().replace('#', '');
  if (s.length === 3) s = s[0]+s[0]+s[1]+s[1]+s[2]+s[2];
  if (!/^[0-9a-fA-F]{6}$/.test(s)) return fb;
  return [parseInt(s.slice(0,2),16), parseInt(s.slice(2,4),16), parseInt(s.slice(4,6),16)];
};
const mix = (a, b, t) => [a[0]+(b[0]-a[0])*t|0, a[1]+(b[1]-a[1])*t|0, a[2]+(b[2]-a[2])*t|0];
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const cl1 = v => v > 1 ? 1 : v < 0 ? 0 : v;

export function create(ctx) {
  /* ---------- state ---------- */
  let W = 0, H = 0, baseR = 100;
  const C = { x: 0, y: 0, r: 100 };
  let mode = 'garg', state = 'idle';
  let glowK = 1, react = 1.4, smoothMs = 130, sizeK = 1;
  let E = 0, S = 0, coolT = -1e9, flash = 0, dim = 0, beam = 0, lastT = 0;
  let agentStep = 0, moonLabels = null;
  let lf = null; // last fillStyle string (avoid redundant sets)

  const hex = { ...SCENE_DEFAULTS.garg };
  const Pal = {}, Str = {};
  const L_r2r1 = new Array(LUTN), L_cr2 = new Array(LUTN);
  const G = {};

  /* ---------- static particle data ---------- */
  const NS = 520, sCos = new Float32Array(NS), sSin = new Float32Array(NS), sD = new Float32Array(NS), sZ = new Float32Array(NS), sTw = new Float32Array(NS);
  for (let i = 0; i < NS; i++) { const a = Math.random()*TAU; sCos[i] = Math.cos(a); sSin[i] = Math.sin(a); sD[i] = Math.random(); sZ[i] = Math.random(); sTw[i] = Math.random()*6; }

  // Gargantua disk
  const ND = 1700, dR = new Float32Array(ND), dA = new Float32Array(ND), dS = new Float32Array(ND), dH = new Float32Array(ND), dHeat = new Float32Array(ND), dBin = new Uint8Array(ND);
  for (let i = 0; i < ND; i++) {
    const r = 1.3 + Math.pow(Math.random(), 1.5)*2.6;
    dR[i] = r; dA[i] = Math.random()*TAU; dS[i] = .9/Math.pow(r, 1.5); dH[i] = (Math.random()-.5)*.04;
    dHeat[i] = Math.max(0, 1-(r-1.3)/2.6); dBin[i] = Math.min(HBINS-1, ((r-1.3)/2.6*HBINS)|0);
  }

  // Saturn rings + planet + moons
  const BANDS = [[1.42,1.72,.8],[1.8,2.28,1],[2.36,2.62,.55]];
  const NR = 3200, rR = new Float32Array(NR), rA = new Float32Array(NR), rS = new Float32Array(NR), rW = new Float32Array(NR), rLi = new Uint8Array(NR), rBin = new Uint8Array(NR);
  for (let i = 0; i < NR; i++) {
    const b = BANDS[Math.random() < .25 ? 0 : Math.random() < .75 ? 1 : 2];
    const r = b[0] + Math.random()*(b[1]-b[0]), f = cl1((r-1.42)/1.2);
    rR[i] = r; rA[i] = Math.random()*TAU; rS[i] = .45/Math.pow(r, 1.5); rW[i] = b[2];
    rLi[i] = ((1-f)*LUTM + .5)|0; rBin[i] = Math.min(HBINS-1, ((r-1.42)/1.2*HBINS)|0);
  }
  const NB = 1300, bx = new Float32Array(NB), by = new Float32Array(NB), bz = new Float32Array(NB), bn = new Float32Array(NB);
  for (let i = 0; i < NB; i++) { const u = Math.random()*2-1, th = Math.random()*TAU, s = Math.sqrt(1-u*u); bx[i] = s*Math.cos(th); by[i] = u; bz[i] = s*Math.sin(th); bn[i] = Math.random(); }
  const MOONS = [{ r:3.05, a:0, s:.5 }, { r:3.45, a:2.2, s:.38 }, { r:3.85, a:4.1, s:.3 }];

  // Pulsar ring, field-loop shape, tendril band map
  const NP = 900, pR = new Float32Array(NP), pA = new Float32Array(NP), pS = new Float32Array(NP), pLi = new Uint8Array(NP), pAl = new Float32Array(NP);
  for (let i = 0; i < NP; i++) { const r = 1.5 + Math.random()*.55, f = (r-1.5)/.55; pR[i] = r; pA[i] = Math.random()*TAU; pS[i] = .8/Math.pow(r, 1.5); pLi[i] = ((1-f)*LUTM+.5)|0; pAl[i] = 1-f*.5; }
  const LOOPK = 41, loopX = new Float32Array(LOOPK), loopY = new Float32Array(LOOPK);
  for (let k = 0; k < LOOPK; k++) { const th = .12 + k/40*(Math.PI-.24), s2 = Math.sin(th)**2; loopX[k] = Math.sin(th)*s2; loopY[k] = -Math.cos(th)*s2; }
  const NT = 180, tBand = new Uint8Array(NT);
  for (let i = 0; i < NT; i++) tBand[i] = Math.min(11, ((1-Math.cos(i/NT*TAU))/2*12)|0); // low pitch on the right, high on the left
  const nz = (i, t) => .5 + .5*Math.sin(i*12.9898 + t*3.1)*Math.sin(i*4.13 + t*1.7);

  /* ---------- pools ---------- */
  const NSH = 16, shT0 = new Float64Array(NSH), shS = new Float32Array(NSH), shOn = new Uint8Array(NSH);
  const NBU = 600, uX = new Float32Array(NBU), uY = new Float32Array(NBU), uVX = new Float32Array(NBU), uVY = new Float32Array(NBU), uL = new Float32Array(NBU);
  let uNext = 0;
  const fF = new Float32Array(NSH), fK = new Float32Array(NSH); let nF = 0;
  const hW = new Float32Array(HBINS);

  /* ---------- colour / gradient caches ---------- */
  function rebuildColors() {
    for (const k of Object.keys(hex)) { Pal[k] = hexRgb(hex[k], Pal[k] || [0,0,0]); Str[k] = rgb(Pal[k]); }
    for (let i = 0; i < LUTN; i++) { L_r2r1[i] = rgb(mix(Pal.ring2, Pal.ring1, i/LUTM)); L_cr2[i] = rgb(mix(Pal.core, Pal.ring2, i/LUTM*.45)); }
    const unitRadial = (c, r0) => { const g = ctx.createRadialGradient(0,0,r0,0,0,1); g.addColorStop(0, rgba(c,1)); g.addColorStop(1, rgba(c,0)); return g; };
    G.glow = unitRadial(Pal.glow, 0); G.core = unitRadial(Pal.core, 0);
    G.eGlow = unitRadial(Pal.glow, .4); G.eRing2 = unitRadial(Pal.ring2, .4);
    G.jet = ctx.createLinearGradient(0,0,0,1); G.jet.addColorStop(0, rgba(Pal.jet,1)); G.jet.addColorStop(1, rgba(Pal.jet,0));
    G.ball = ctx.createRadialGradient(-.3,-.3,.1,0,0,1); G.ball.addColorStop(0,'#0a0c12'); G.ball.addColorStop(.85,'#000'); G.ball.addColorStop(1, rgba(Pal.core,.9));
    rebuildGeom();
  }
  function rebuildGeom() {
    if (!Pal.jet) return;
    const bl = Math.hypot(W, H) || 1, R0 = C.r*.36;
    G.beam = ctx.createRadialGradient(C.x, C.y, R0*.5, C.x, C.y, Math.max(R0*.5+1, bl*.38));
    G.beam.addColorStop(0, rgba(Pal.jet,1)); G.beam.addColorStop(1, rgba(Pal.jet,0));
  }

  /* ---------- helpers ---------- */
  const fs = s => { if (s !== lf) { ctx.fillStyle = s; lf = s; } };
  function glow(g, x, y, R, al) {
    const a = al*glowK; if (a <= 0 || R <= 0) return;
    ctx.save(); ctx.translate(x, y); ctx.scale(R, R); ctx.globalAlpha = a > 1 ? 1 : a; ctx.fillStyle = g; ctx.fillRect(-1,-1,2,2); ctx.restore(); lf = null;
  }
  function ellipseGlow(g, R, tilt, al) {
    const a = al*glowK; if (a <= 0 || R <= 0) return;
    ctx.save(); ctx.translate(C.x, C.y); ctx.scale(R, R*tilt); ctx.globalAlpha = a > 1 ? 1 : a; ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(0,0,1,0,TAU); ctx.fill(); ctx.restore(); lf = null;
  }
  function bg() { ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1; ctx.shadowBlur = 0; lf = null; fs(Str.bg); ctx.fillRect(0,0,W,H); }

  function starfield(t, inward) {
    const max = Math.hypot(W, H)/2; fs(Str.stars); ctx.strokeStyle = Str.stars; ctx.lineWidth = 1;
    for (let i = 0; i < NS; i++) {
      let d = sD[i]; const z = sZ[i];
      if (inward) { d = (d - t*.02*(.3+z)*(1+E*3)) % 1; if (d < 0) d += 1; }
      const x = C.x + sCos[i]*d*max*1.25, y = C.y + sSin[i]*d*max*.95;
      const al = (.2+.6*z)*(.6+.4*Math.sin(t*2+sTw[i]))*(inward ? Math.min(1, d*3) : 1);
      ctx.globalAlpha = cl1(al); const sz = z > .88 ? 1.7 : 1; ctx.fillRect(x, y, sz, sz);
      if (inward && E > .35 && z > .6) { ctx.globalAlpha = cl1(al*.4); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x+sCos[i]*E*14, y+sSin[i]*E*10); ctx.stroke(); }
    }
  }
  function onset(t, a) {
    let k = -1, old = Infinity;
    for (let i = 0; i < NSH; i++) { if (!shOn[i]) { k = i; break; } if (shT0[i] < old) { old = shT0[i]; k = i; } }
    shOn[k] = 1; shT0[k] = t; shS[k] = a; flash = 1;
    const n = 26 + (a*40|0), yk = mode === 'pulsar' ? 1 : .6;
    for (let j = 0; j < n; j++) {
      const an = Math.random()*TAU, v = (1.2+Math.random()*2.4)*C.r*(.6+a), i = uNext; uNext = (uNext+1) % NBU;
      uX[i] = C.x + Math.cos(an)*C.r*.7; uY[i] = C.y + Math.sin(an)*C.r*.7*yk; uVX[i] = Math.cos(an)*v; uVY[i] = Math.sin(an)*v*.6; uL[i] = 1;
    }
  }
  function drawShocks(t, tilt, base, sphere) {
    ctx.strokeStyle = Str.shock;
    for (let i = 0; i < NSH; i++) {
      if (!shOn[i]) continue;
      const age = t - shT0[i], s = shS[i], life = 1 - age/SHOCK_LIFE;
      const r = base + age*C.r*2.4*(.7+s), al = life*(.4+s*.6);
      ctx.globalAlpha = cl1(al); ctx.lineWidth = 1 + 3*life;
      ctx.beginPath(); ctx.ellipse(C.x, C.y, r, r*tilt, 0, 0, TAU); ctx.stroke();
      if (sphere) { ctx.globalAlpha = cl1(al*.35); ctx.beginPath(); ctx.arc(C.x, C.y, r*.8, 0, TAU); ctx.stroke(); }
    }
  }
  function drawBursts(dt) {
    for (let i = 0; i < NBU; i++) {
      let l = uL[i]; if (l <= 0) continue;
      l -= dt*1.1; uL[i] = l; if (l <= 0) continue;
      uX[i] += uVX[i]*dt; uY[i] += uVY[i]*dt; uVX[i] *= .985; uVY[i] *= .985;
      fs(L_r2r1[(l*LUTM+.5)|0]); ctx.globalAlpha = l; const z = 1 + l*1.8; ctx.fillRect(uX[i], uY[i], z, z);
    }
  }
  function fillHist(sig, maxDelay) {
    const h = sig && typeof sig.hist === 'function' ? sig.hist : null;
    for (let b = 0; b < HBINS; b++) { const v = h ? +h((b+.5)/HBINS*maxDelay) : E; hW[b] = v > 0 ? (v > 1 ? 1 : v) : 0; }
  }
  const sp = () => SPEED[state] ?? .35;

  /* ---------- 1 · GARGANTUA ---------- */
  function diskPass(front, R, tilt, t) {
    const amb = .65 + E*.9, back = front ? 1 : .7;
    for (let i = 0; i < ND; i++) {
      const a = dA[i], sn = Math.sin(a); if ((sn > 0) !== front) continue;
      const r = dR[i], heat = dHeat[i];
      const dop = 1 + .65*Math.cos(a+.4), wave = 1 + hW[dBin[i]]*.5*Math.sin(r*9 - t*14);
      ctx.globalAlpha = cl1((.18+.8*heat)*dop*amb*wave*back);
      fs(heat > .82 ? Str.core : L_r2r1[(heat*LUTM+.5)|0]);
      const z2 = .9 + heat*2.1; ctx.fillRect(C.x + Math.cos(a)*r*R, C.y + sn*r*R*tilt + dH[i]*R, z2, z2);
    }
  }
  function garg(t, dt) {
    bg(); starfield(t, state !== 'idle' && state !== 'sleeping');
    const R = C.r*.5, tilt = .2, spd = sp()*(1+E*3);
    ctx.globalCompositeOperation = 'lighter';
    ellipseGlow(G.eGlow, R*4.4, tilt*1.4, .22+E*.35); glow(G.glow, C.x, C.y, R*3, .10+E*.12);
    for (let i = 0; i < ND; i++) dA[i] += dS[i]*dt*spd;
    diskPass(false, R, tilt, t);
    // lensed image of the far disk, bent over the top and under the bottom
    const amb = .7 + E*.9;
    for (let i = 0; i < ND; i += 2) {
      const a = dA[i], heat = dHeat[i], th = a + Math.PI, s = Math.sin(th), top = s < 0;
      const rl = R*(1.06 + (dR[i]-1.3)*.2);
      ctx.globalAlpha = cl1((.08+.55*heat)*(top ? 1 : .4)*amb*(1+.5*Math.cos(a+.4)));
      fs(heat > .8 ? Str.core : L_r2r1[(heat*LUTM+.5)|0]);
      const z = 1.2 + heat; ctx.fillRect(C.x + Math.cos(th)*rl, C.y + s*rl*.94, z, z);
    }
    // jets
    const jet = Math.min(1, Math.max(0, E-.25)*1.2 + flash*.3);
    if (jet > .02) {
      const L = R*(.8+jet*2), w = R*(.04+jet*.06), y0 = -R*.1/L;
      for (const dirY of [-1, 1]) {
        ctx.save(); ctx.translate(C.x, C.y + dirY*R); ctx.scale(1, dirY*L);
        ctx.globalAlpha = Math.min(1, .55*jet); ctx.fillStyle = G.jet;
        ctx.beginPath(); ctx.moveTo(-w*.4, y0); ctx.lineTo(-w, 1); ctx.lineTo(w, 1); ctx.lineTo(w*.4, y0); ctx.fill(); ctx.restore();
      }
      lf = null;
    }
    ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    fs('#000'); ctx.beginPath(); ctx.arc(C.x, C.y, R, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = Str.core; ctx.globalAlpha = cl1(.6+E*.4); ctx.lineWidth = 1.4 + E*3 + flash*2;
    ctx.shadowColor = Str.glow; ctx.shadowBlur = (16+E*40)*glowK;
    ctx.beginPath(); ctx.arc(C.x, C.y, R*1.015, 0, TAU); ctx.stroke(); ctx.shadowBlur = 0;
    diskPass(true, R, tilt, t);
    drawShocks(t, tilt, R*1.2, true); drawBursts(dt);
  }

  /* ---------- 2 · SATURN PRIME ---------- */
  function ringPass(front, R, tilt, t) {
    const amb = .75 + E*.8, RR = R*R;
    for (let i = 0; i < NR; i++) {
      const a = rA[i], z0 = Math.sin(a); if ((z0 > 0) !== front) continue;
      const x0 = Math.cos(a), pr = rR[i];
      let g = 0; for (let j = 0; j < nF; j++) { const d = pr - fF[j]; g += Math.exp(-d*d*28)*fK[j]; }
      const r = pr + hW[rBin[i]]*.05*Math.sin(pr*16 - t*12) + g*.08;
      const dx = x0*r*R, dy = z0*r*R*tilt - g*R*.06;
      if (!front && dx*dx + dy*dy < RR) continue;
      ctx.globalAlpha = cl1((.4+.5*rW[i])*amb + g*.9); fs(L_r2r1[rLi[i]]);
      const z = 1.2 + g*1.6; ctx.fillRect(C.x+dx, C.y+dy, z, z);
    }
  }
  function saturn(t, dt) {
    bg(); starfield(t, false);
    const R = C.r*.5*(1+E*.05), tilt = .24 + .02*Math.sin(t*.25), spd = sp()*(1+E*1.5);
    ctx.globalCompositeOperation = 'lighter';
    glow(G.glow, C.x, C.y, R*3.6, .12+E*.15); ellipseGlow(G.eRing2, R*3, tilt, .10+E*.2);
    nF = 0;
    for (let i = 0; i < NSH; i++) if (shOn[i]) { const age = t - shT0[i]; fF[nF] = 1.35 + age*1.9; fK[nF] = (1-age/SHOCK_LIFE)*(.5+shS[i]); nF++; }
    for (let i = 0; i < NR; i++) rA[i] += rS[i]*dt*spd;
    ringPass(false, R, tilt, t);
    // planet
    ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1; fs(Str.bg);
    ctx.beginPath(); ctx.arc(C.x, C.y, R*.98, 0, TAU); ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    const ry = t*.18*spd, cY = Math.cos(ry), sY = Math.sin(ry), cX = Math.cos(.3), sX = Math.sin(.3), amb = .75 + E*.5;
    for (let i = 0; i < NB; i++) {
      const n = bn[i], d = 1 + E*.07*Math.sin(n*50 + t*10), x = bx[i]*d, y = by[i]*d, z = bz[i]*d;
      const X = x*cY + z*sY, Z0 = -x*sY + z*cY, Y = y*cX - Z0*sX, Z = y*sX + Z0*cX;
      if (Z < -.1) continue;
      const band = .5 + .5*Math.sin(y*11 + n*.3), k = (Z+1)/2;
      fs(L_cr2[(band*LUTM+.5)|0]); ctx.globalAlpha = cl1((.25+.7*k)*amb);
      const z2 = .9 + k*1.7; ctx.fillRect(C.x + X*R, C.y + Y*R, z2, z2);
    }
    glow(G.core, C.x, C.y, R*1.05, .12 + E*.25 + flash*.2);
    // aurora
    const au = Math.max(0, E-.1)*1.4 + flash*.3;
    if (au > .02) {
      ctx.strokeStyle = Str.jet; ctx.globalAlpha = Math.min(1, au*.7); ctx.lineWidth = 2 + au*5;
      ctx.shadowColor = Str.jet; ctx.shadowBlur = 20*glowK;
      for (const s2 of [-1, 1]) { ctx.beginPath(); ctx.ellipse(C.x, C.y + s2*R*.82, R*.42*(1+au*.2), R*.1, 0, 0, TAU); ctx.stroke(); }
      ctx.shadowBlur = 0;
    }
    ringPass(true, R, tilt, t);
    // moons (agent steps in the mockup)
    for (let i = 0; i < MOONS.length; i++) {
      const m = MOONS[i]; m.a += m.s*dt*spd*.5;
      const x = C.x + Math.cos(m.a)*m.r*R, y = C.y + Math.sin(m.a)*m.r*R*tilt, live = i === agentStep, done = agentStep >= 0 && i < agentStep;
      if (live) glow(G.glow, x, y, 26, .5 + .3*Math.sin(t*5));
      fs(live ? Str.core : done ? Str.ring1 : Str.stars); ctx.globalAlpha = live ? 1 : done ? .8 : .45;
      ctx.beginPath(); ctx.arc(x, y, live ? 5 : 3.5, 0, TAU); ctx.fill();
      if (moonLabels && moonLabels[i]) {
        ctx.font = '500 10px "IBM Plex Mono",monospace'; ctx.textAlign = 'center';
        fs(Str.stars); ctx.globalAlpha = live ? .85 : .4; ctx.fillText(String(moonLabels[i]).toUpperCase(), x, y - 12); ctx.textAlign = 'left';
      }
    }
    drawShocks(t, tilt, R*2.7, false); drawBursts(dt);
  }

  /* ---------- 3 · PULSAR ---------- */
  function pRingPass(front, R, tilt) {
    const amb = .3 + E*.7, RR = R*R, k = R*1.6;
    for (let i = 0; i < NP; i++) {
      const a = pA[i], z = Math.sin(a); if ((z > 0) !== front) continue;
      const dx = Math.cos(a)*pR[i]*k, dy = z*pR[i]*k*tilt;
      if (!front && dx*dx + dy*dy < RR) continue;
      fs(L_r2r1[pLi[i]]); ctx.globalAlpha = cl1(amb*pAl[i]); ctx.fillRect(C.x+dx, C.y+dy, 1.3, 1.3);
    }
  }
  function pulsar(t, dt, bands) {
    bg(); starfield(t, state === 'speaking');
    const R = C.r*.36*(1+E*.06), tilt = .3, spd = sp()*(1+E*4); beam += dt*(.5 + spd*.9);
    ctx.globalCompositeOperation = 'lighter';
    glow(G.glow, C.x, C.y, R*5, .10+E*.18);
    // magnetic field loops (dipole) — each loop pair rides two pitch bands
    ctx.strokeStyle = Str.ring2; ctx.lineWidth = 1;
    for (let m = 1; m <= 6; m++) {
      const em = bands ? E*.5 + (bands[2*m-2] + bands[2*m-1])*.25 : E;
      const L = R*(1.6 + m*.55)*(1 + em*.25*Math.sin(t*6 + m));
      ctx.globalAlpha = cl1((.08 + em*.25)*(1 - m/8));
      for (let sx = -1; sx <= 1; sx += 2) {
        ctx.beginPath(); ctx.moveTo(C.x + sx*loopX[0]*L, C.y + loopY[0]*L);
        for (let k = 1; k < LOOPK; k++) ctx.lineTo(C.x + sx*loopX[k]*L, C.y + loopY[k]*L);
        ctx.stroke();
      }
    }
    // beams
    const bl = Math.hypot(W, H), bAl = cl1(Math.min(1, .05 + E*.16 + flash*.28)*glowK), w = .08 + E*.06;
    for (let o = 0; o < 2; o++) {
      const an = beam + o*Math.PI;
      ctx.fillStyle = G.beam; ctx.globalAlpha = bAl; ctx.beginPath(); ctx.moveTo(C.x, C.y);
      ctx.lineTo(C.x + Math.cos(an-w)*bl, C.y + Math.sin(an-w)*bl*.55); ctx.lineTo(C.x + Math.cos(an+w)*bl, C.y + Math.sin(an+w)*bl*.55); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = Str.jet; ctx.globalAlpha = bAl*.9; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(C.x, C.y); ctx.lineTo(C.x + Math.cos(an)*bl, C.y + Math.sin(an)*bl*.55); ctx.stroke();
    }
    lf = null;
    for (let i = 0; i < NP; i++) pA[i] += pS[i]*dt*spd;
    pRingPass(false, R, tilt);
    // corona tendrils — each tendril rides one pitch band
    ctx.strokeStyle = Str.core; ctx.lineWidth = 1; ctx.globalAlpha = cl1(.18 + E*.5);
    const tn = t*(1 + E*2);
    for (let i = 0; i < NT; i++) {
      const an = i/NT*TAU + t*.05, eT = bands ? E*.55 + bands[tBand[i]]*.45 : E;
      const n = nz(i, tn), len = R*(.06 + (.08 + eT*.9 + flash*.3)*n*n), bend = Math.sin(t*2 + i)*.15;
      ctx.beginPath(); ctx.moveTo(C.x + Math.cos(an)*R, C.y + Math.sin(an)*R);
      ctx.quadraticCurveTo(C.x + Math.cos(an+bend)*(R+len*.6), C.y + Math.sin(an+bend)*(R+len*.6), C.x + Math.cos(an+bend*1.6)*(R+len), C.y + Math.sin(an+bend*1.6)*(R+len));
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over'; ctx.globalAlpha = 1;
    ctx.save(); ctx.translate(C.x, C.y); ctx.scale(R, R); ctx.fillStyle = G.ball; ctx.beginPath(); ctx.arc(0, 0, 1, 0, TAU); ctx.fill(); ctx.restore(); lf = null;
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = Str.core; ctx.globalAlpha = cl1(.5 + E*.5); ctx.lineWidth = 1 + E*2.5 + flash*2;
    ctx.shadowColor = Str.glow; ctx.shadowBlur = (20 + E*40)*glowK;
    ctx.beginPath(); ctx.arc(C.x, C.y, R, 0, TAU); ctx.stroke(); ctx.shadowBlur = 0;
    pRingPass(true, R, tilt);
    drawShocks(t, .92, R*1.2, false); drawBursts(dt);
  }

  function clearFx() { shOn.fill(0); uL.fill(0); }
  rebuildColors();

  return {
    resize(w, h, cx, cy, r) {
      W = +w || 0; H = +h || 0; C.x = +cx || 0; C.y = +cy || 0; baseR = Math.max(1, +r || 100); C.r = baseR*sizeK; rebuildGeom();
    },
    setColors(map) {
      if (!map) return;
      for (const k of Object.keys(hex)) if (map[k] && hexRgb(map[k], null)) hex[k] = map[k];
      rebuildColors();
    },
    setLevels(o) {
      if (!o) return;
      if (Number.isFinite(o.glowK)) glowK = Math.max(0, o.glowK)/100;
      if (Number.isFinite(o.react)) react = Math.max(0, o.react)/100;
      if (Number.isFinite(o.smooth)) smoothMs = Math.max(16, o.smooth);
      if (Number.isFinite(o.size)) { sizeK = Math.max(.1, o.size)/100; C.r = baseR*sizeK; rebuildGeom(); }
    },
    setMode(id) { const m = MODE_ALIAS[String(id).toLowerCase()]; if (m && m !== mode) { mode = m; clearFx(); } },
    setState(s) { if (s in SPEED) state = s; },
    // Optional extra (not in the shared interface): Saturn moons as agent steps. step -1 = none live.
    setAgentStep(step, labels) { agentStep = Number.isFinite(step) ? step|0 : 0; if (labels !== undefined) moonLabels = labels; },
    draw(t, dt, sig) {
      dt = dt > 0 ? Math.min(.05, dt) : 0;
      if (t < lastT) clearFx(); lastT = t;
      // amplitude: live voice, with the mockup's state-driven ambient floor (scaled by reactivity like the mockup)
      let a = sig && Number.isFinite(sig.a) ? sig.a : 0;
      const busy = state === 'thinking' || state === 'painting';
      const floor = state === 'sleeping' ? .01 : busy ? .16 + .08*Math.sin(t*5) : .04 + .03*Math.sin(t*1.3);
      a = cl1(Math.max(a, floor*react));
      const bands = sig && sig.bands && sig.bands.length >= 12 ? sig.bands : null;
      // follow: fast attack (.55/frame @60fps), release time constant = smooth level
      const kA = 1 - Math.pow(.45, dt*60), kR = 1 - Math.exp(-dt*1000/smoothMs);
      E += (a - E)*(a > E ? kA : kR);
      S += (a - S)*(1 - Math.pow(.97, dt*60));
      flash *= Math.pow(.02, dt);
      if ((state === 'speaking' || state === 'listening') && a > S + .24 && t - coolT > .16) { coolT = t; onset(t, a); }
      for (let i = 0; i < NSH; i++) if (shOn[i] && t - shT0[i] > SHOCK_LIFE) shOn[i] = 0;
      dim += ((state === 'sleeping' ? .72 : 0) - dim)*(1 - Math.exp(-dt*3));

      if (mode === 'garg') { fillHist(sig, 1.67); garg(t, dt); }
      else if (mode === 'saturn') { fillHist(sig, 1.6); saturn(t, dt); }
      else pulsar(t, dt, bands);

      ctx.globalCompositeOperation = 'source-over'; ctx.shadowBlur = 0;
      if (dim > .005) { ctx.globalAlpha = dim; fs(Str.bg); ctx.fillRect(0, 0, W, H); }
      ctx.globalAlpha = 1;
    },
  };
}
