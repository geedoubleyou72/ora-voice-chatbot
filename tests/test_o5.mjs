// A4 O5 — stage frame rate at rest.   node tests/test_o5.mjs
let pass = 0, fail = 0;
const ok = (c, m) => { if (c) { pass++; console.log('  ok   ' + m); } else { fail++; console.log('  FAIL ' + m); } };

const { register } = await import('node:module');
const root = new URL('../', import.meta.url).href;
register('data:text/javascript,' + encodeURIComponent(
  `export async function resolve(s, c, n) { if (s.startsWith('/static/')) return n('${root}' + s.slice(1), c); return n(s, c); }`));
let now = 0;
globalThis.performance = { now: () => now };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
const { Stage } = await import('../static/orb/stage.js');

// drive Stage.prototype._frame with a 60 Hz rAF for one second, count real draws
function run(me, startMs) {
  let draws = 0;
  me.r = { draw() { draws++; }, setState() {} };
  for (let i = 0; i < 60; i++) { now = startMs + i * 1000 / 60; Stage.prototype._frame.call(me, now); }
  return draws;
}
function mk(state, audioAgo, stateAgo) {
  now = 100000;
  return { running: true, lastTs: 0, cost: [], costAt: now, formId: 'saturn', engine: {}, sig: {}, _report() {},
    _signal() {}, _resting: Stage.prototype._resting, drawState: state, audioAt: now / 1000 - audioAgo, stateAt: now / 1000 - stateAgo,
    cv: { classList: { contains: () => false } } };
}

console.log('stage frame rate');
const rest = run(mk('idle', 30, 30), 100000);
ok(rest >= 28 && rest <= 32, `idle, no voice for 30 s → ~30 draws/s (${rest})`);
const speak = run(mk('speaking', 0, 0), 100000);
ok(speak >= 58, `speaking → full rate (${speak})`);
const justSpoke = run(mk('idle', 0.5, 30), 100000);
ok(justSpoke >= 58, `voice 0.5 s ago → full rate (${justSpoke})`);
const thinking = run(mk('thinking', 30, 30), 100000);
ok(thinking >= 58, `thinking → full rate, so her first word isn't drawn late (${thinking})`);
const changed = run(mk('idle', 30, 0.5), 100000);
ok(changed >= 58, `state changed 0.5 s ago → full rate while the form settles (${changed})`);
const fading = mk('idle', 30, 30); fading.cv = { classList: { contains: (c) => c === 'fade' } };
ok(run(fading, 100000) >= 58, 'form crossfade → full rate');

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
