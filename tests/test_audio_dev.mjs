// node tests/test_audio_dev.mjs — A9 device matching + engine device switching against fake browser audio APIs
import { matchDevice, listOf, looseLabel, OraEngine } from '../static/engine.js';
let pass = 0, fail = 0;
const ok = (c, n) => { if (c) { pass++; console.log('  ok   ' + n); } else { fail++; console.log('  FAIL ' + n); } };

// ---- pure matching
const RAW = [
  { kind: 'audioinput', deviceId: 'default', label: 'Default - Microphone Array (Realtek(R) Audio)' },
  { kind: 'audioinput', deviceId: 'communications', label: 'Communications - Microphone Array (Realtek(R) Audio)' },
  { kind: 'audioinput', deviceId: 'yeti2', label: 'Microphone (Yeti Stereo Microphone) (b58e:9e84)' },
  { kind: 'audioinput', deviceId: 'rt', label: 'Microphone Array (Realtek(R) Audio)' },
  { kind: 'audiooutput', deviceId: 'default', label: 'Default - Speakers (Realtek(R) Audio)' },
  { kind: 'audiooutput', deviceId: 'mon', label: 'Studio Monitors (Focusrite USB Audio)' },
  { kind: 'videoinput', deviceId: 'cam', label: 'BRIO' },
];
const ins = listOf(RAW, 'audioinput'), outs = listOf(RAW, 'audiooutput');
ok(ins.length === 2 && !ins.some((d) => d.id === 'default' || d.id === 'communications'), 'virtual default/communications endpoints dropped');
ok(outs.length === 1 && outs[0].id === 'mon', 'outputs listed, video ignored');
ok(matchDevice(ins, '', '').how === 'default', 'nothing saved → Windows default');
ok(matchDevice(ins, 'yeti2', 'whatever').how === 'id', 'saved id present → matched by id');
let m = matchDevice(ins, 'yeti-OLD', 'Microphone (Yeti Stereo Microphone) (b58e:9e84)');
ok(m.how === 'label' && m.id === 'yeti2', 'Windows re-numbered the id → matched by name, new id returned');
m = matchDevice(ins, 'yeti-OLD', 'Microphone (Yeti Stereo Microphone)');
ok(m.how === 'label' && m.id === 'yeti2', 'name without the USB vid:pid suffix still matches');
ok(looseLabel('2- Microphone (Yeti) (b58e:9e84)') === 'microphone (yeti)', 'loose label strips "2- " prefix + vid:pid');
ok(matchDevice(outs, 'hdmi', 'LG ULTRAGEAR').how === 'missing', 'unplugged device → missing');
ok(matchDevice([{ id: '', label: '' }], 'x', '').how === 'missing', 'hidden list (no names) never matches by empty label');

// ---- engine with fake AudioContext / mediaDevices
const log = [];
class FakeNode { connect(x) { return x || this; } disconnect() {} }
class FakeCtx {
  constructor() { this.state = 'running'; this.sampleRate = 24000; this.currentTime = 0; this.sinkId = ''; this.destination = new FakeNode();
    this.audioWorklet = { addModule: async () => {} }; }
  async setSinkId(id) { if (id === 'gone') { const e = new Error('not found'); e.name = 'NotFoundError'; throw e; } this.sinkId = id; log.push('sink:' + id); }
  createGain() { const g = new FakeNode(); g.gain = { value: 1, setValueAtTime() {}, linearRampToValueAtTime() {} }; return g; }
  createAnalyser() { const a = new FakeNode(); a.fftSize = 512; a.frequencyBinCount = 256; a.getFloatTimeDomainData = (b) => b.fill(0.25); return a; }
  createMediaStreamSource(st) { const n = new FakeNode(); n.stream = st; return n; }
  createOscillator() { const o = new FakeNode(); o.frequency = {}; o.start = () => log.push('osc'); o.stop = () => {}; return o; }
  async resume() {} async close() { this.state = 'closed'; }
}
globalThis.AudioContext = FakeCtx;
globalThis.AudioWorkletNode = class extends FakeNode { constructor() { super(); this.port = { postMessage() {}, onmessage: null }; } };
const tracks = [];
const mkStream = (label) => { const t = { label, stopped: false, stop() { this.stopped = true; }, onended: null }; tracks.push(t); return { getAudioTracks: () => [t], getTracks: () => [t] }; };
const present = new Set(['yeti2', 'rt']);
Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices: {
  async getUserMedia({ audio }) { const id = audio.deviceId && audio.deviceId.exact; log.push('gum:' + (id || 'default'));
    if (id && !present.has(id)) { const e = new Error('no'); e.name = 'OverconstrainedError'; throw e; }
    return mkStream(id ? 'Mic ' + id : 'Default mic'); },
  async enumerateDevices() { return RAW; }, addEventListener() {} } }, configurable: true });

const e = new OraEngine();
const fallbacks = []; e.on('device_fallback', (d) => fallbacks.push(d));
e.send = () => {};
ok(e.sinkSupport() === 'context', 'AudioContext.setSinkId detected');
const dv = await e.devices();
ok(!dv.hidden && dv.inputs.length === 2 && dv.defaultOutput === 'Speakers (Realtek(R) Audio)', 'devices(): lists + Windows default name');

let r = await e.setOutput('mon');
ok(r.deferred && e.outputId === 'mon', 'speakers chosen before playback exists → deferred');
await e.ensurePlayback();
ok(e.outCtx.sinkId === 'mon', 'deferred sink applied when the playback context is created');
r = await e.setOutput('gone');
ok(!r.ok && e.outputId === '' && e.outCtx.sinkId === '' && fallbacks.at(-1).kind === 'output', 'missing speakers → Windows default + device_fallback');
await e.testTone();
ok(log.filter((x) => x === 'osc').length === 2, 'test tone plays two notes through the output graph');

e.inputId = 'yeti-OLD';
await e.startMic();
ok(e.micOn && e.inputId === '' && fallbacks.at(-1).kind === 'input' && fallbacks.at(-1).id === 'yeti-OLD', 'stale saved mic → opens Windows default + device_fallback');
const firstSrc = e.micSrc;
r = await e.setInput('yeti2');
ok(r.live && e.inputId === 'yeti2' && e.micLabel === 'Mic yeti2' && e.micSrc !== firstSrc, 'switching mic while listening swaps the source live');
ok(tracks[tracks.length - 2].stopped, 'previous mic track released');
const lv = e.inputLevel();
ok(lv > 0.5 && lv < 1, `input level reads the live mic (${lv.toFixed(2)})`);
tracks.at(-1).onended();
ok(fallbacks.at(-1).lost === true, 'mic unplugged mid-listen → device_fallback lost');
await e.stopMic();
ok(e.inputLevel() === null, 'no level when the mic is closed and no check is running');
await e.previewStart('rt');
ok(e.inputLevel() > 0 && e._pv.id === 'rt', 'mic check opens a preview stream (nothing sent)');
await e.setInput('yeti2');
ok(e._pv && e._pv.id === 'yeti2' && !e.micOn, 'changing mic during a check moves the check, mic stays closed');
await e.startMic();
ok(e._pv === null && e.micOn, 'Listen closes the mic check first');

// ---- A4 O3: init races + stats cleanup
{
  let ctxs = 0; const Base = globalThis.AudioContext;
  globalThis.AudioContext = class extends Base { constructor(...a) { super(...a); ctxs++; } };
  const e2 = new OraEngine(); e2.send = () => {};
  await Promise.all([e2.ensurePlayback(), e2.ensurePlayback(), e2.ensurePlayback()]);
  ok(ctxs === 1, `three racing playback inits → one AudioContext (${ctxs})`);
  const gum0 = log.filter((x) => x.startsWith('gum:')).length;
  await Promise.all([e2.startMic('rt'), e2.startMic('rt')]);
  ok(log.filter((x) => x.startsWith('gum:')).length - gum0 === 1 && e2.micOn, 'double Listen while opening → one mic stream');
  const p = e2.stopMic(); await p; ok(!e2.micOn, 'stop after start leaves the mic closed');
  const st = e2.startMic('rt'); const sp = e2.stopMic(); await Promise.all([st, sp]);
  ok(!e2.micOn, 'stop pressed while the mic is still opening → mic ends closed');
  for (let t = 1; t <= 12; t++) await e2._onJson({ type: 'audio_start', turn: t, sample_rate: 24000 });
  ok(Object.keys(e2._turnStats).length === 8, `turn stats capped at 8 (${Object.keys(e2._turnStats).length})`);
  await e2._onJson({ type: 'cancel', turn: 12 });
  ok(Object.keys(e2._turnStats).length === 0, 'cancel drops the stats of cancelled turns');
  globalThis.AudioContext = Base;
}
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
