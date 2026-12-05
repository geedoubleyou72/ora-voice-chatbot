import fs from 'fs';
// node tests/test_playback_hold.mjs — the Claude wait (audio_hold) must not count as an underrun
const src = fs.readFileSync(new URL('../static/worklets/playback.js', import.meta.url), 'utf8');
// simpler: eval with a mutable clock via globalThis
globalThis.sampleRate = 24000; globalThis.currentTime = 0;
globalThis.AudioWorkletProcessor = class { constructor() { this.port = { postMessage: (m) => globalThis.__msgs.push(m) }; } };
let P; globalThis.registerProcessor = (n, c) => { P = c; };
(0, eval)(src);
function sim(useHold) {
  globalThis.__msgs = [];
  const p = new P(); p.onMessage({ type: 'config', prebufferMs: 300, maxPrebufferMs: 900, stepMs: 120, keepAliveDb: -60 });
  const out = [[new Float32Array(128)]];
  const tick = (sec) => { for (let i = 0; i < sec * 24000 / 128; i++) { p.process([], out); globalThis.currentTime += 128 / 24000; } };
  const push = (sec) => p.onMessage({ type: 'push', turn: 7, pcm: new Int16Array(sec * 24000).fill(3000), rate: 24000 });
  push(1.2);                                   // the filler
  if (useHold) p.onMessage({ type: 'hold', turn: 7 });
  tick(3.0);                                   // filler plays, then 1.8 s waiting on Claude
  push(2.0); p.onMessage({ type: 'end', turn: 7 });
  tick(3.0);
  const ended = globalThis.__msgs.find((m) => m.type === 'ended');
  const under = globalThis.__msgs.filter((m) => m.type === 'underrun').length;
  return { underrunMsgs: under, underruns: ended.underruns, gapMs: ended.gapMs, heldMs: ended.heldMs, prebufferMs: ended.prebufferMs, playedS: ended.playedS };
}
console.log('without hold:', JSON.stringify(sim(false)));
console.log('with hold:   ', JSON.stringify(sim(true)));
const a = sim(false), b = sim(true);
const ok = a.underruns === 1 && b.underruns === 0 && b.heldMs > 1500 && b.prebufferMs === 300 && b.gapMs === 0;
console.log(ok ? 'PASS' : 'FAIL'); process.exit(ok ? 0 : 1);
