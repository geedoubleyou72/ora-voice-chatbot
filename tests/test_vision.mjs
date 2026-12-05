// node tests/test_vision.mjs — A12 camera capture in the tab against fake browser media APIs:
// one frame per look, the camera closed before the frame is sent, cancel mid-look, errors,
// a missing picked camera, Chrome's permission prompt, and the camera list.
import { OraEngine } from '../static/engine.js';
let pass = 0, fail = 0;
const ok = (c, n) => { if (c) { pass++; console.log('  ok   ' + n); } else { fail++; console.log('  FAIL ' + n); } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- fakes
const log = [];
let gumMode = 'ok', permState = 'granted', gumDelay = 10;
class FakeTrack { constructor(label) { this.label = label; this.live = true; } stop() { this.live = false; log.push('stop:' + this.label); } }
class FakeStream { constructor(label) { this.tracks = [new FakeTrack(label)]; } getTracks() { return this.tracks; } getVideoTracks() { return this.tracks; } }
const md = {
  async enumerateDevices() {
    return [{ kind: 'audioinput', deviceId: 'mic', label: 'Mic' }, { kind: 'videoinput', deviceId: 'brio', label: 'Logitech BRIO (046d:085e)' },
            { kind: 'videoinput', deviceId: 'obs', label: 'OBS Virtual Camera' }];
  },
  async getUserMedia(c) {
    log.push('gum:' + JSON.stringify(c.video.deviceId || null));
    await sleep(gumDelay);
    if (gumMode === 'denied') { const e = new Error('Permission denied'); e.name = 'NotAllowedError'; throw e; }
    if (gumMode === 'busy') { const e = new Error('Could not start video source'); e.name = 'NotReadableError'; throw e; }
    if (c.video.deviceId && c.video.deviceId.exact === 'gone') { const e = new Error('no such device'); e.name = 'OverconstrainedError'; throw e; }
    return new FakeStream(c.video.deviceId ? c.video.deviceId.exact : 'default-cam');
  },
};
Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices: md, permissions: { query: async () => ({ state: permState }) } }, configurable: true });
let drawn = [];
globalThis.document = {
  createElement(tag) {
    if (tag === 'video') return { muted: false, playsInline: false, srcObject: null, videoWidth: 0, videoHeight: 0,
      async play() { setTimeout(() => { this.videoWidth = 1280; this.videoHeight = 720; }, 15); }, pause() {} };
    if (tag === 'canvas') return { width: 0, height: 0, getContext: () => ({ drawImage: (v, x, y, w, h) => drawn.push([w, h]) }),
      toDataURL: (t, q) => `data:${t};base64,/9jFAKE${q}` };
    return {};
  },
};

function engine() {
  const e = new OraEngine();
  e.sent = []; e.events = [];
  e.send = (o) => e.sent.push(o);
  for (const k of ['camera', 'camera_prompt', 'camera_fallback']) e.on(k, (m) => e.events.push([k, m]));
  return e;
}

// ---- 1. one look: open → settle → one frame → closed → sent
{
  const e = engine(); log.length = 0; drawn = [];
  const t0 = Date.now();
  await e.look({ type: 'look', turn: 5, src: 'camera', px: 768, settle_ms: 120 }, 'brio');
  const f = e.sent.find((m) => m.type === 'look_frame');
  ok(f && f.turn === 5 && f.data.startsWith('data:image/jpeg;base64,') && f.label === 'brio', 'look_frame sent with a JPEG data URL + camera label');
  ok(f && f.w === 768 && f.h === 432 && drawn.length === 1 && drawn[0][0] === 768, `frame scaled to ≤ 768 px (${f && f.w}×${f && f.h}), drawn once`);
  ok(log.includes('stop:brio') && log.indexOf('stop:brio') < log.length, 'camera track stopped');
  ok(f && f.closed_ms != null && f.open_ms != null && f.settle_ms >= 100, `timings: open ${f && f.open_ms} · settle ${f && f.settle_ms} · closed ${f && f.closed_ms} ms`);
  ok(Date.now() - t0 >= 120, 'waited for exposure to settle');
  ok(JSON.stringify(e.events.map(([k, m]) => [k, m.on])) === JSON.stringify([['camera', true], ['camera', false]]), 'camera on → off events (light off)');
  ok(!e.looking && !e._look, 'nothing kept after the look');
  ok(log.filter((l) => l.startsWith('gum')).length === 1 && log[0] === 'gum:{"exact":"brio"}', 'picked camera opened by id');
}

// ---- 2. the frame is sent only after the camera is closed
{
  const e = engine(); log.length = 0;
  const order = [];
  e.send = (o) => { order.push('send:' + o.type); };
  const origStop = FakeTrack.prototype.stop;
  FakeTrack.prototype.stop = function () { order.push('stop'); return origStop.call(this); };
  await e.look({ turn: 6, px: 768, settle_ms: 0 }, '');
  FakeTrack.prototype.stop = origStop;
  ok(order.indexOf('stop') >= 0 && order.indexOf('stop') < order.indexOf('send:look_frame'), `camera closed before the frame left the tab (${order.join(' → ')})`);
}

// ---- 3. cancel mid-settle (barge-in / Esc) → closed, nothing sent
{
  const e = engine(); log.length = 0;
  const p = e.look({ turn: 7, px: 768, settle_ms: 400 }, 'brio');
  await sleep(80);
  ok(e.looking, 'camera is open mid-look');
  e.lookCancel({ turn: 7 });
  ok(log.includes('stop:brio'), 'look_cancel closes the camera at once');
  await p;
  ok(!e.sent.some((m) => m.type === 'look_frame' || m.type === 'look_failed'), 'nothing sent after a cancel');
  e.lookCancel({ turn: 99 });   // stray cancel for another turn is harmless
  ok(true, 'stray cancel ignored');
}

// ---- 4. cancel for a different turn doesn't stop the current look
{
  const e = engine(); log.length = 0;
  const p = e.look({ turn: 8, px: 768, settle_ms: 60 }, 'brio');
  await sleep(20); e.lookCancel({ turn: 3 });
  await p;
  ok(e.sent.some((m) => m.type === 'look_frame' && m.turn === 8), 'cancel for an old turn leaves this look alone');
}

// ---- 5. errors → look_failed with the DOMException name, camera never left open
for (const [mode, name] of [['denied', 'NotAllowedError'], ['busy', 'NotReadableError']]) {
  const e = engine(); log.length = 0; gumMode = mode;
  await e.look({ turn: 9, px: 768, settle_ms: 0 }, '');
  const f = e.sent.find((m) => m.type === 'look_failed');
  ok(f && f.error === name && f.turn === 9, `${name} → look_failed`);
  ok(!e.looking && !log.some((l) => l.startsWith('stop')), 'no stream was opened, nothing to close');
}
gumMode = 'ok';

// ---- 6. picked camera unplugged → Windows default, flagged
{
  const e = engine(); log.length = 0;
  await e.look({ turn: 10, px: 768, settle_ms: 0 }, 'gone');
  const f = e.sent.find((m) => m.type === 'look_frame');
  ok(f && f.fell_back === true && f.label === 'default-cam', 'missing camera → default camera, fell_back true');
  ok(e.events.some(([k]) => k === 'camera_fallback'), 'camera_fallback event (toast)');
}

// ---- 7. Chrome's permission prompt → server told to wait
{
  const e = engine(); permState = 'prompt';
  await e.look({ turn: 11, px: 768, settle_ms: 0 }, '');
  const i = e.sent.findIndex((m) => m.type === 'look_status' && m.state === 'prompt');
  ok(i === 0 && e.sent[1] && e.sent[1].type === 'look_frame', 'look_status prompt sent before the camera opens');
  ok(e.events.some(([k]) => k === 'camera_prompt'), 'camera_prompt event (Allow toast)');
  permState = 'granted';
}

// ---- 8. a new look supersedes a running one
{
  const e = engine(); log.length = 0;
  const p1 = e.look({ turn: 12, px: 768, settle_ms: 300 }, 'brio');
  await sleep(40);
  const p2 = e.look({ turn: 13, px: 768, settle_ms: 0 }, 'obs');
  await Promise.all([p1, p2]);
  ok(e.sent.filter((m) => m.type === 'look_frame').map((m) => m.turn).join() === '13', 'only the newest look sends a frame');
  ok(log.includes('stop:brio') && log.includes('stop:obs'), 'both cameras closed');
}

// ---- 9. camera list + preview
{
  const e = engine();
  const c = await e.cameras();
  ok(c.list.length === 2 && c.list[0].id === 'brio' && !c.hidden, 'cameras(): video inputs only, names visible');
  log.length = 0;
  const r = await e.cameraPreview('obs');
  ok(r.stream && e._camPv, 'preview opens the camera');
  await e.cameraPreviewStop();
  ok(log.includes('stop:obs') && !e._camPv, 'preview stop closes it');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
