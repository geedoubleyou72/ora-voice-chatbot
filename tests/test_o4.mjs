// node tests/test_o4.mjs — A4 O4 browser-side fixes (REVIEW-2026-10-09) against fake browser audio APIs
import fs from 'fs';
let pass = 0, fail = 0;
const ok = (c, n) => { if (c) { pass++; console.log('  ok   ' + n); } else { fail++; console.log('  FAIL ' + n); } };
const tick = () => new Promise((r) => setTimeout(r, 0));

// ---------------------------------------------------------------- worklet (#1)
{
  const src = fs.readFileSync(new URL('../static/worklets/playback.js', import.meta.url), 'utf8');
  globalThis.sampleRate = 24000; globalThis.currentTime = 0; globalThis.__msgs = [];
  globalThis.AudioWorkletProcessor = class { constructor() { this.port = { postMessage: (m) => globalThis.__msgs.push(m) }; } };
  let P; globalThis.registerProcessor = (n, c) => { P = c; };
  (0, eval)(src);
  const run = (useSession) => {
    globalThis.__msgs = [];
    const p = new P(); p.onMessage({ type: 'config', prebufferMs: 100 });
    const out = [[new Float32Array(128)]];
    const play = (s) => { for (let i = 0; i < s * 24000 / 128; i++) { p.process([], out); globalThis.currentTime += 128 / 24000; } };
    const say = (turn) => { p.onMessage({ type: 'push', turn, pcm: new Int16Array(4800).fill(2000), rate: 24000 }); p.onMessage({ type: 'end', turn }); play(0.5); };
    say(5); say(6);
    p.onMessage({ type: 'flush', rampMs: 0 });          // server died → engine.stopPlayback(0)
    if (useSession) p.onMessage({ type: 'session' });   // new server session said hello
    say(1);                                               // its first turn is turn 1 again
    return globalThis.__msgs.filter((m) => m.type === 'ended').map((m) => m.turn);
  };
  ok(JSON.stringify(run(false)) === '[5,6]', '#1 repro: without a session reset, turn 1 after a restart is dropped as stale');
  ok(JSON.stringify(run(true)) === '[5,6,1]', '#1 fix: after {type:session} the new session\'s turn 1 plays');
}

// ---------------------------------------------------------------- engine fakes
const posted = [];
class FakeNode { connect(x) { return x || this; } disconnect() {} }
let addModuleFail = false;
class FakeCtx {
  constructor() { this.state = 'running'; this.sampleRate = 24000; this.currentTime = 0; this.destination = new FakeNode(); this.closed = false;
    this.audioWorklet = { addModule: async () => { await tick(); if (addModuleFail) throw new Error('addModule failed'); } }; FakeCtx.all.push(this); }
  createGain() { const g = new FakeNode(); g.gain = { value: 1 }; return g; }
  createAnalyser() { const a = new FakeNode(); a.fftSize = 512; a.frequencyBinCount = 256; a.getFloatTimeDomainData = (b) => b.fill(0.1); return a; }
  createMediaStreamSource() { return new FakeNode(); }
  async resume() {} async close() { if (FakeCtx.closeDelay) await new Promise((r) => setTimeout(r, FakeCtx.closeDelay)); this.state = 'closed'; this.closed = true; }
}
FakeCtx.all = [];
globalThis.AudioContext = FakeCtx;
globalThis.AudioWorkletNode = class extends FakeNode { constructor() { super(); this.port = { postMessage: (m) => posted.push(m), onmessage: null }; } };
globalThis.CustomEvent = globalThis.CustomEvent || class extends Event { constructor(t, o) { super(t); this.detail = o && o.detail; } };
const tracks = [];
const mkStream = () => { const t = { label: 'mic', stopped: false, stop() { this.stopped = true; } }; tracks.push(t); return { getAudioTracks: () => [t], getTracks: () => [t] }; };
let gumDelay = 0;
Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices: {
  async getUserMedia() { if (gumDelay) await new Promise((r) => setTimeout(r, gumDelay)); return mkStream(); },
  async enumerateDevices() { return []; }, addEventListener() {} } }, configurable: true });

const { OraEngine } = await import('../static/engine.js');
const HELLO = { type: 'hello', sample_rate: 24000, settings: { values: {} }, voices: [], state: 'idle', health: null };

// ---------------------------------------------------------------- #1 / #2 / #15 hello
{
  const e = new OraEngine(); const sent = []; e.send = (o) => sent.push(o);
  await e._onJson({ ...HELLO });
  await tick(); await tick();
  ok(!!e.outNode, 'playback node created after hello');
  // a turn plays, then the server restarts
  await e._onJson({ type: 'audio_start', turn: 4, sample_rate: 24000 });
  e.micOn = true;                                   // the user was listening
  posted.length = 0; sent.length = 0;
  await e._onJson({ ...HELLO });                    // reconnect → new session's hello
  ok(posted.some((m) => m.type === 'session'), '#1 hello resets the worklet turn state');
  ok(e.turn === 0 && Object.keys(e._turnStats).length === 0, '#1 hello resets engine.turn + turn stats');
  ok(sent.some((m) => m.type === 'mic' && m.on === true), '#2 hello re-announces the open mic to the new session');
  e.micOn = false; sent.length = 0;
  await e._onJson({ ...HELLO });
  ok(!sent.some((m) => m.type === 'mic'), '#2 no mic message when the mic is off');

  // #15: hello is emitted before the playback init settles, and a failed init is logged, not thrown
  const e2 = new OraEngine(); const s2 = []; e2.send = (o) => s2.push(o);
  let helloAt = null; e2.on('hello', () => { helloAt = e2.outNode ? 'after' : 'before'; });
  addModuleFail = true;
  let threw = false;
  try { await e2._onJson({ ...HELLO }); } catch (x) { threw = true; }
  await tick(); await tick(); await tick();
  ok(helloAt === 'before', '#15 hello emitted before the awaited playback init');
  ok(!threw, '#15 a failed playback init does not reject the hello handler');
  ok(s2.some((m) => m.type === 'log' && /playback init failed/.test(m.text)), '#15 failed playback init is logged to the server');
  ok(FakeCtx.all.at(-1).closed, '#14 a failed addModule closes the playback AudioContext');
  addModuleFail = false;
}

// ---------------------------------------------------------------- #13 stopMic racing startMic
{
  const e = new OraEngine(); e.send = () => {};
  await e.startMic();
  const first = tracks.at(-1);
  FakeCtx.closeDelay = 20;                          // Chrome's close() takes a while
  const stopping = e.stopMic();                     // awaits ctx.close() …
  const starting = e.startMic();                    // … while Listen is pressed again
  await stopping; await starting; await tick(); FakeCtx.closeDelay = 0;
  ok(first.stopped, '#13 the old mic track is stopped');
  ok(e.micOn && e.micStream && !tracks.at(-1).stopped && e.micCtx && !e.micCtx.closed, '#13 the new mic keeps its stream/context (not orphaned)');
  await e.stopMic();
  ok(tracks.every((t) => t.stopped), '#13 every mic track released after the final stop');
}

// ---------------------------------------------------------------- #14 capture worklet failure
{
  const e = new OraEngine(); e.send = () => {};
  addModuleFail = true;
  let threw = false;
  try { await e.startMic(); } catch (x) { threw = true; }
  addModuleFail = false;
  ok(threw && !e.micOn, '#14 startMic reports the failure');
  ok(tracks.at(-1).stopped && FakeCtx.all.at(-1).closed && !e.micStream, '#14 failed capture init releases the mic stream + AudioContext');
}

// ---------------------------------------------------------------- #29 double-click Check
{
  const e = new OraEngine(); e.send = () => {};
  gumDelay = 5;
  const n0 = tracks.length;
  const a = e.previewStart(''), b = e.previewStart('');
  await a; await b; gumDelay = 0;
  const mine = tracks.slice(n0);
  ok(mine.length === 2 && mine.filter((t) => !t.stopped).length === 1, '#29 double Check click leaves exactly one live preview stream');
  await e.previewStop(true);
  ok(mine.every((t) => t.stopped), '#29 previewStop releases it');
  // a Check still opening when Listen is pressed is cancelled
  gumDelay = 5; const n1 = tracks.length;
  const p = e.previewStart('');
  await e.startMic(); await p; gumDelay = 0;
  ok(!e._pv && tracks.slice(n1).filter((t) => !t.stopped).length === 1, '#29 Listen cancels a preview that was still opening');
  await e.stopMic();
}


// ---------------------------------------------------------------- #29 stage + saturn + capKeys
{
  const { register } = await import('node:module');
  const root = new URL('../', import.meta.url).href;
  register('data:text/javascript,' + encodeURIComponent(
    `export async function resolve(s, c, n) { if (s.startsWith('/static/')) return n('${root}' + s.slice(1), c); return n(s, c); }`));
  globalThis.requestAnimationFrame = (fn) => { globalThis.__raf = fn; return 1; };
  globalThis.cancelAnimationFrame = () => {};
  const { Stage } = await import('../static/orb/stage.js');
  const logs = [];
  let fails = 1;
  const me = { running: true, lastTs: 0, cost: [], costAt: 0, formId: 'saturn', engine: { send: (m) => logs.push(m) },
    _signal() {}, _resting() { return false; }, sig: {}, r: { draw() { if (fails-- > 0) throw new Error('bad frame'); } }, _report() {} };
  Stage.prototype._frame.call(me, 1000);
  ok(me.running && globalThis.__raf, '#29 one failed draw no longer stops the stage');
  Stage.prototype._frame.call(me, 1020);
  ok(me.drawErrs === 0 && logs.length === 1 && /frame skipped/.test(logs[0].text), '#29 the next frame draws; the error was logged once');
  fails = 1000;
  for (let i = 0; i < 70 && me.running; i++) Stage.prototype._frame.call(me, 2000 + i * 20);
  ok(!me.running && logs.some((m) => /60 failed frames/.test(m.text)), '#29 a form failing every frame is still stopped (60 in a row)');

  const saturn = await import('../static/orb/saturn.js');
  let grads = 0, styles = 0;
  const g2d = () => ({ createRadialGradient() { grads++; return { addColorStop() {} }; }, fillRect() {}, drawImage() {},
    set fillStyle(v) { styles++; }, get fillStyle() { return ''; }, globalAlpha: 1, globalCompositeOperation: '' });
  const mk = (w, h) => ({ width: w, height: h, getContext: () => g2d() });
  const ctx = g2d();
  const api = saturn.create(ctx, mk);
  api.setColors({}); api.resize(800, 600, 400, 300, 120);
  const before = grads;
  const sig = { a: 0.3, bands: new Float32Array(12), hist: () => 0 };
  for (let f = 0; f < 10; f++) api.draw(f / 60, 1 / 60, sig);
  ok(grads - before === 1, `#29 saturn builds its glow gradient once, not every frame (${grads - before} in 10 frames)`);
}

console.log(`${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
