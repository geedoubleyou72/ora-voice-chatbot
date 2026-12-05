/*
 * ORA browser engine — WebSocket + mic capture + playback. No DOM in here;
 * the UI subscribes to events. Binary frames both ways:
 *   up:   raw Int16 PCM @16 kHz (512-sample frames)
 *   down: 12-byte header (u32 turn, u32 seq, u8 kind, u8 flags, u16) + Int16 PCM @24 kHz
 */

// ---------------------------------------------------------------- A9 devices (pure, unit-tested in node)
// Chrome on Windows adds two virtual endpoints that follow Windows; ORA shows those as "Windows default".
export const VIRTUAL_IDS = new Set(['default', 'communications']);
export function listOf(devices, kind) {
  return (devices || []).filter((d) => d.kind === kind && !VIRTUAL_IDS.has(d.deviceId)).map((d) => ({ id: d.deviceId, label: d.label || '' }));
}
// "Mic (Blue Yeti) (046d:0ab7)" and "Mic (Blue Yeti)" are the same device after a driver/USB-port change
export const looseLabel = (s) => String(s || '').replace(/\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$/i, '').replace(/^\d+\s*-\s*/, '').trim().toLowerCase();
/** Match a saved choice to the devices present now: by id, then by name (Windows re-numbers ids). */
export function matchDevice(list, id, label) {
  if (!id && !label) return { id: '', label: '', how: 'default' };
  const byId = id ? list.find((d) => d.id === id) : null;
  if (byId) return { id: byId.id, label: byId.label, how: 'id' };
  if (label) {
    const hit = list.find((d) => d.label === label) || list.find((d) => d.label && looseLabel(d.label) === looseLabel(label));
    if (hit) return { id: hit.id, label: hit.label, how: 'label' };
  }
  return { id: '', label: '', how: 'missing' };
}
const MIC_BASE = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1, sampleRate: 16000 };
export class OraEngine extends EventTarget {
  constructor() {
    super();
    this.ws = null;
    this.connected = false;
    this.micOn = false;
    this.micCtx = null; this.micNode = null; this.micStream = null;
    this.outCtx = null; this.outNode = null; this.outGain = null;
    this.state = 'idle';
    this.sampleRate = 24000;
    this.prebufferMs = 200;
    this.settings = null;
    this.voices = [];
    this.health = null;
    this.turn = 0;
    this._reconnectTimer = null;
    this._turnStats = {};
    this._flushAt = 0;
    this.inputId = ''; this.outputId = ''; this.micLabel = ''; this.micSrc = null; this._pv = null;   // A9: active devices ('' = Windows default)
  }

  emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }
  on(type, fn) { this.addEventListener(type, (e) => fn(e.detail)); return this; }

  // ------------------------------------------------------------ websocket
  connect() {
    const url = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';
    const ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { this.connected = true; this.emit('connected'); };
    ws.onclose = () => {
      this.connected = false; this.emit('disconnected');
      this.stopPlayback(0);
      this._reconnectTimer = setTimeout(() => this.connect(), 1500);
    };
    ws.onerror = () => {};
    ws.onmessage = (ev) => this._onMessage(ev);
    this.ws = ws;
  }

  _onMessage(ev) {
    if (ev.data instanceof ArrayBuffer) { this._onBinary(ev.data); return; }
    let m;
    try { m = JSON.parse(ev.data); } catch (e) { this.badFrames = (this.badFrames || 0) + 1; return; }   // A4 O5: was an uncaught throw
    this._onJson(m);
  }

  send(obj) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(obj)); }

  _onBinary(buf) {
    const dv = new DataView(buf);
    const turn = dv.getUint32(0, true), seq = dv.getUint32(4, true), kind = dv.getUint8(8);
    if (kind === 2) { this.outNode && this.outNode.port.postMessage({ type: 'end', turn }); return; }
    if (!this.outNode) return;
    const pcm = new Int16Array(buf, 12);
    const copy = new Int16Array(pcm);             // detach from the 12-byte-offset buffer
    this.outNode.port.postMessage({ type: 'push', turn, seq, pcm: copy, rate: this.sampleRate }, [copy.buffer]);
  }

  async _onJson(m) {
    switch (m.type) {
      case 'hello':
        this.sampleRate = m.sample_rate; this.settings = m.settings; this.voices = m.voices;
        if (m.settings && m.settings.values && m.settings.values.keepalive_db != null) this.keepAliveDb = m.settings.values.keepalive_db;
        this.health = m.health; this.state = m.state; this.speaker = m.speaker || null;
        // O4 #1: a new server session numbers turns from 1 again — reset ours and the worklet's
        this.turn = 0; this._turnStats = {};
        if (this.outNode) this.outNode.port.postMessage({ type: 'session' });
        // O4 #2: the mic stayed open across the reconnect — tell the new session, or ORA is deaf
        if (this.micOn) { this.send({ type: 'mic', on: true }); this.send({ type: 'mic_in_use', label: this.micLabel }); }
        // O4 #15: emit hello before the (awaited) playback init so later messages can't overwrite
        // its state, and a failed init can't stop the UI from initialising
        this.emit(m.type, m); this.emit('message', m);
        this.ensurePlayback().catch((e) => this.log('error', `playback init failed: ${e && (e.message || e)}`));
        return;
      case 'state': this.state = m.state; break;
      case 'audio_hold': if (this.outNode) this.outNode.port.postMessage({ type: 'hold', turn: m.turn }); break;
      case 'audio_start':
        this.turn = m.turn; this.sampleRate = m.sample_rate || this.sampleRate;
        this._turnStats[m.turn] = { t0: performance.now() };
        { const ks = Object.keys(this._turnStats); if (ks.length > 8) for (const k of ks.slice(0, ks.length - 8)) delete this._turnStats[k]; }
        if (m.prebuffer_ms != null) this.prebufferMs = m.prebuffer_ms;   // used when the playback node is created later
        if (this.outNode) this.outNode.port.postMessage({ type: 'config', prebufferMs: m.prebuffer_ms });
        await this.ensurePlayback();
        break;
      case 'cancel': {
        this._flushAt = performance.now(); this.stopPlayback(40);
        const upto = m.turn != null ? m.turn : this.turn;            // A4 O3: cancelled turns never send 'ended' — drop their stats
        for (const k of Object.keys(this._turnStats)) if (+k <= upto) delete this._turnStats[k];
        break;
      }
      case 'settings':
        if (this.settings) this.settings.values = m.values;
        if (m.values && m.values.keepalive_db != null && m.values.keepalive_db !== this.keepAliveDb) {
          this.keepAliveDb = m.values.keepalive_db;
          if (this.outNode) this.outNode.port.postMessage({ type: 'config', keepAliveDb: this.keepAliveDb });
        }
        if (m.values && m.values.prebuffer_ms != null && m.values.prebuffer_ms !== this.prebufferMs) {
          this.prebufferMs = m.values.prebuffer_ms;
          if (this.outNode) this.outNode.port.postMessage({ type: 'config', prebufferMs: this.prebufferMs });
        }
        break;
      case 'health': this.health = m; if (m.speaker) this.speaker = m.speaker; break;
      case 'speaker_status': this.speaker = m; break;
      case 'advisor': this.advisor = m; if (m.values && this.settings) this.settings.values = m.values; break;
    }
    this.emit(m.type, m);
    this.emit('message', m);
  }

  // ------------------------------------------------------------ playback
  // A4 O3: one init at a time — 'hello' and 'audio_start' racing used to build a second AudioContext
  ensurePlayback() {
    if (this._pbInit) return this._pbInit;
    this._pbInit = this._ensurePlayback().finally(() => { this._pbInit = null; });
    return this._pbInit;
  }

  async _ensurePlayback() {
    if (this.outCtx && this.outCtx.state !== 'closed') {
      if (this.outCtx.state === 'suspended') { try { await this.outCtx.resume(); } catch (e) {} }
      return;
    }
    let ctx;
    try { ctx = new AudioContext({ sampleRate: this.sampleRate, latencyHint: 'interactive' }); }
    catch (e) { ctx = new AudioContext({ latencyHint: 'interactive' }); }
    let node;
    try {                                       // O4 #14: a failed worklet load must not leak the context
      await ctx.audioWorklet.addModule('/static/worklets/playback.js');
      node = new AudioWorkletNode(ctx, 'ora-playback', { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1] });
    } catch (e) { try { await ctx.close(); } catch (x) {} throw e; }
    const gain = ctx.createGain();
    node.connect(gain).connect(ctx.destination);
    // A5 stage: a tap on ORA's voice for level + pitch bands (read-only, no effect on playback)
    const an = ctx.createAnalyser(); an.fftSize = 1024; an.smoothingTimeConstant = 0.45; node.connect(an);
    this.outAn = an;
    node.port.onmessage = (e) => this._onPlayback(e.data);
    node.port.postMessage({ type: 'config', prebufferMs: this.prebufferMs, maxPrebufferMs: 900, stepMs: 120, keepAliveDb: this.keepAliveDb });
    this.outCtx = ctx; this.outNode = node; this.outGain = gain;
    if (this.outputId) await this.setOutput(this.outputId);
    if (ctx.state === 'suspended') { try { await ctx.resume(); } catch (e) {} }
    this.emit('playback_ready', { rate: ctx.sampleRate });
  }

  _onPlayback(m) {
    if (m.type === 'started') {
      const s = this._turnStats[m.turn]; if (s) s.firstAudioMs = Math.round(performance.now() - s.t0);
    } else if (m.type === 'ended') {
      const s = this._turnStats[m.turn] || {};
      this.send({ type: 'playback', turn: m.turn, first_audio_ms: s.firstAudioMs, underruns: m.underruns,
                  chunks: m.chunks, audio_s: m.playedS, prebuffer_ms: m.prebufferMs, gap_ms: m.gapMs, held_ms: m.heldMs, peak: m.peak,
                  ctx_state: this.outCtx && this.outCtx.state, ctx_rate: this.outCtx && this.outCtx.sampleRate });
      delete this._turnStats[m.turn];
    } else if (m.type === 'flushed') {
      if (this._flushAt) { this.send({ type: 'playback', turn: m.turn, flush_ms: Math.round(performance.now() - this._flushAt) }); this._flushAt = 0; }
    }
    this.emit('playback', m);
  }

  // Output devices (USB/Bluetooth/HDMI endpoints especially) swallow the first
  // few hundred ms after a stream opens. Wait until the context clock has
  // really been running, and at least `pauseMs` since the call, before the
  // greeting — that is both the "slight pause" and the anti-clip guard.
  async primeOutput(pauseMs) {
    const t0 = performance.now();
    await this.ensurePlayback();
    const ctx = this.outCtx;
    const live = 0.3;                                   // s of running clock = device awake
    const deadline = t0 + Math.max(pauseMs || 0, 0) + 3000;
    while (ctx && ctx.state !== 'closed' && (ctx.state !== 'running' || ctx.currentTime < live) && performance.now() < deadline) {
      if (ctx.state === 'suspended') { try { await ctx.resume(); } catch (e) {} }
      await new Promise((r) => setTimeout(r, 30));
    }
    const left = (pauseMs || 0) - (performance.now() - t0);
    if (left > 0) await new Promise((r) => setTimeout(r, left));
  }

  /**
   * A5 stage: live voice level (0..1) and 12 log-spaced pitch bands (80 Hz – 5 kHz, 0..1)
   * from ORA's playback ('out') or your mic ('mic'). Fills `bands`; returns the level.
   */
  voiceSignal(which, bands) {
    const an = which === 'out' ? this.outAn : this.micAn;
    if (!an) { bands.fill(0); return 0; }
    const tb = (this._sigT && this._sigT.length === an.fftSize) ? this._sigT : (this._sigT = new Float32Array(an.fftSize));
    const fb = (this._sigF && this._sigF.length === an.frequencyBinCount) ? this._sigF : (this._sigF = new Uint8Array(an.frequencyBinCount));
    an.getFloatTimeDomainData(tb);
    let s = 0; for (let i = 0; i < tb.length; i++) s += tb[i] * tb[i];
    const db = 10 * Math.log10(s / tb.length + 1e-12);
    const level = Math.max(0, Math.min(1, (db + 50) / 40));          // -50 dB → 0, -10 dB → 1 (keep-alive hum stays dark)
    an.getByteFrequencyData(fb);
    const nyq = an.context.sampleRate / 2, n = fb.length;
    for (let b = 0; b < 12; b++) {
      const lo = 80 * Math.pow(5000 / 80, b / 12), hi = 80 * Math.pow(5000 / 80, (b + 1) / 12);
      const i0 = Math.max(1, Math.floor(lo / nyq * n)), i1 = Math.max(i0 + 1, Math.min(n, Math.ceil(hi / nyq * n)));
      let m = 0; for (let i = i0; i < i1; i++) m = Math.max(m, fb[i]);
      bands[b] = level > 0 ? Math.pow(m / 255, 1.6) : 0;
    }
    return level;
  }

  stopPlayback(rampMs) { if (this.outNode) this.outNode.port.postMessage({ type: 'flush', rampMs }); }

  // ------------------------------------------------------------ mic
  // A9: open the chosen mic; if it is gone/busy, open the Windows default and say so (device_fallback)
  async _openMic(id) {
    const audio = { ...MIC_BASE };
    if (id) audio.deviceId = { exact: id };
    try { return { stream: await navigator.mediaDevices.getUserMedia({ audio }), id: id || '' }; }
    catch (e) {
      if (!id || !/Overconstrained|NotFound|NotReadable|Abort/i.test(String(e && e.name))) throw e;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { ...MIC_BASE } });
      this.emit('device_fallback', { kind: 'input', id, error: String(e.name) });
      return { stream, id: '' };
    }
  }

  _watchTrack(stream) {
    const tr = stream.getAudioTracks()[0];
    this.micLabel = (tr && tr.label) || '';
    this.send({ type: 'mic_in_use', label: this.micLabel });   // A13: the server picks this mic's voiceprint
    if (tr) tr.onended = () => { if (this.micOn && this.micStream === stream) this.emit('device_fallback', { kind: 'input', id: this.inputId, error: 'ended', lost: true }); };
  }

  // A4 O3: a double Listen / push-to-talk while the mic is opening shares the first attempt
  startMic(deviceId = this.inputId) {
    if (this.micOn) return Promise.resolve();
    if (this._micStarting) return this._micStarting;
    this._micStarting = this._startMic(deviceId).finally(() => { this._micStarting = null; });
    return this._micStarting;
  }

  async _startMic(deviceId) {
    await this.previewStop(true);
    const opened = await this._openMic(deviceId);
    this.micStream = opened.stream; this.inputId = opened.id; this._watchTrack(opened.stream);
    let ctx, src, node;
    try {                                       // O4 #14: any failure here releases the mic + context
      try { ctx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' }); }
      catch (e) { ctx = new AudioContext({ latencyHint: 'interactive' }); }
      await ctx.audioWorklet.addModule('/static/worklets/capture.js');
      src = ctx.createMediaStreamSource(this.micStream);
      node = new AudioWorkletNode(ctx, 'ora-capture', { numberOfInputs: 1, numberOfOutputs: 0 });
    } catch (e) {
      try { opened.stream.getTracks().forEach((t) => t.stop()); } catch (x) {}
      if (ctx) { try { await ctx.close(); } catch (x) {} }
      if (this.micStream === opened.stream) this.micStream = null;
      throw e;
    }
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'frame') { if (this.ws && this.ws.readyState === 1 && this.micOn) this.ws.send(m.buf); }
      else if (m.type === 'level') this.emit('mic_level', m);
    };
    src.connect(node); this.micSrc = src;
    const an = ctx.createAnalyser(); an.fftSize = 512; an.smoothingTimeConstant = 0.45; src.connect(an);   // A5 stage tap
    this.micAn = an;
    this.micCtx = ctx; this.micNode = node;
    this.micOn = true;
    this.send({ type: 'mic', on: true });
    this.emit('mic', { on: true, rate: ctx.sampleRate });
    await this.ensurePlayback();
  }

  async stopMic() {
    if (this._micStarting) { try { await this._micStarting; } catch (e) {} }
    if (!this.micOn) return;
    this.micOn = false;
    this.send({ type: 'mic', on: false });
    // O4 #13: take the handles and clear the fields BEFORE awaiting — a startMic racing this
    // close used to have its fresh stream nulled out (orphaned, mic light stuck on)
    const node = this.micNode, stream = this.micStream, ctx = this.micCtx;
    this.micCtx = this.micNode = this.micStream = this.micSrc = this.micAn = null;
    try { node && node.disconnect(); } catch (e) {}
    try { stream && stream.getTracks().forEach((t) => t.stop()); } catch (e) {}
    this.emit('mic', { on: false });
    try { ctx && (await ctx.close()); } catch (e) {}
  }

  // ------------------------------------------------------------ A9 devices
  sinkSupport() {
    if (typeof AudioContext !== 'undefined' && 'setSinkId' in AudioContext.prototype) return 'context';
    if (typeof HTMLMediaElement !== 'undefined' && 'setSinkId' in HTMLMediaElement.prototype) return 'element';
    return 'none';
  }

  /** What Windows has now. `hidden` = Chrome hides names/ids until the mic has been allowed once. */
  async devices() {
    const md = navigator.mediaDevices;
    if (!md || !md.enumerateDevices) return { inputs: [], outputs: [], hidden: true, defaultInput: '', defaultOutput: '', sink: this.sinkSupport() };
    const all = await md.enumerateDevices();
    const def = (kind) => { const d = all.find((x) => x.kind === kind && x.deviceId === 'default'); return d ? d.label.replace(/^Default\s*-\s*/i, '') : ''; };
    const ins = all.filter((x) => x.kind === 'audioinput');
    return { inputs: listOf(all, 'audioinput'), outputs: listOf(all, 'audiooutput'), hidden: !ins.length || ins.every((x) => !x.label),
             defaultInput: def('audioinput'), defaultOutput: def('audiooutput'), sink: this.sinkSupport() };
  }

  watchDevices() {
    const md = navigator.mediaDevices;
    if (!md || this._watching) return;
    this._watching = true;
    let t = 0;
    md.addEventListener('devicechange', () => { clearTimeout(t); t = setTimeout(() => this.emit('devicechange', {}), 400); });   // Windows fires a burst per plug
  }

  /** Switch the mic. Live while listening (the capture graph stays, only the source changes). */
  async setInput(id) {
    id = id || '';
    if (!this.micOn || !this.micCtx) { this.inputId = id; if (this._pv) await this.previewStart(id); return { live: false, id }; }
    const opened = await this._openMic(id);
    const src = this.micCtx.createMediaStreamSource(opened.stream);
    try { this.micSrc && this.micSrc.disconnect(); } catch (e) {}
    src.connect(this.micNode); src.connect(this.micAn);
    const old = this.micStream;
    this.micStream = opened.stream; this.micSrc = src; this.inputId = opened.id; this._watchTrack(opened.stream);
    try { old && old.getTracks().forEach((t) => { t.onended = null; t.stop(); }); } catch (e) {}
    this.emit('input_changed', { id: opened.id, label: this.micLabel });
    return { live: true, id: opened.id };
  }

  /** Switch the speakers. AudioContext.setSinkId (Chrome/Edge 110+); else an <audio> element sink. */
  async setOutput(id) {
    this.outputId = id || '';
    const mode = this.sinkSupport();
    if (mode === 'none') return { ok: !this.outputId, mode };
    if (!this.outCtx) return { ok: true, mode, deferred: true };          // applied in ensurePlayback
    try { await this._applySink(); return { ok: true, mode }; }
    catch (e) {
      const bad = this.outputId; this.outputId = '';
      try { await this._applySink(); } catch (e2) {}
      this.emit('device_fallback', { kind: 'output', id: bad, error: String(e && e.name) });
      return { ok: false, mode, error: String(e && e.name) };
    }
  }

  async _applySink() {
    const ctx = this.outCtx; if (!ctx) return;
    if (this.sinkSupport() === 'context') { if ((ctx.sinkId || '') !== this.outputId) await ctx.setSinkId(this.outputId); return; }
    if (!this.outputId && !this._sinkEl) return;
    if (!this._sinkEl) {
      const dest = ctx.createMediaStreamDestination();
      try { this.outGain.disconnect(); } catch (e) {}
      this.outGain.connect(dest);
      const el = new Audio(); el.srcObject = dest.stream; this._sinkEl = el;
    }
    await this._sinkEl.setSinkId(this.outputId);
    await this._sinkEl.play();
  }

  /** Two short notes on the chosen speakers (through the same graph as ORA's voice, not the stage tap). */
  async testTone() {
    await this.ensurePlayback();
    const ctx = this.outCtx;
    if (ctx.state === 'suspended') { try { await ctx.resume(); } catch (e) {} }
    const t0 = ctx.currentTime + 0.06;
    [[660, 0], [880, 0.24]].forEach(([f, d]) => {
      const o = ctx.createOscillator(), g = ctx.createGain();
      o.type = 'sine'; o.frequency.value = f; o.connect(g); g.connect(this.outGain);
      const t = t0 + d;
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.22, t + 0.015); g.gain.setValueAtTime(0.22, t + 0.17); g.gain.linearRampToValueAtTime(0, t + 0.22);
      o.start(t); o.stop(t + 0.24); o.onended = () => { try { g.disconnect(); } catch (e) {} };
    });
    return { sink: this.outputId, rate: ctx.sampleRate };
  }

  /** Mic check while ORA isn't listening: a stream + analyser only, nothing goes to the server. */
  async previewStart(id = this.inputId) {
    const token = (this._pvToken = (this._pvToken || 0) + 1);
    await this.previewStop();
    const opened = await this._openMic(id);
    if (token !== this._pvToken) {              // O4 #29: a newer Check click won — release this stream
      try { opened.stream.getTracks().forEach((t) => t.stop()); } catch (e) {}
      return { id: opened.id, label: '', superseded: true };
    }
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(opened.stream);
    const an = ctx.createAnalyser(); an.fftSize = 512; src.connect(an);
    this._pv = { stream: opened.stream, ctx, an, id: opened.id };
    const tr = opened.stream.getAudioTracks()[0];
    return { id: opened.id, label: (tr && tr.label) || '' };
  }

  async previewStop(cancel = false) {
    if (cancel) this._pvToken = (this._pvToken || 0) + 1;
    const p = this._pv; this._pv = null;
    if (!p) return;
    try { p.stream.getTracks().forEach((t) => t.stop()); } catch (e) {}
    try { await p.ctx.close(); } catch (e) {}
  }

  /** 0..1 input level from the live mic or the preview; null when neither is open. */
  inputLevel() {
    const an = this.micOn ? this.micAn : (this._pv && this._pv.an);
    if (!an) return null;
    const tb = (this._lvT && this._lvT.length === an.fftSize) ? this._lvT : (this._lvT = new Float32Array(an.fftSize));
    an.getFloatTimeDomainData(tb);
    let pk = 0; for (let i = 0; i < tb.length; i++) { const a = Math.abs(tb[i]); if (a > pk) pk = a; }
    return Math.max(0, Math.min(1, (20 * Math.log10(pk + 1e-9) + 60) / 54));   // -60 dBFS → 0, -6 dBFS → 1
  }

  // ------------------------------------------------------------ commands
  say(text) { this.send({ type: 'text', text }); }
  imageCancel() { this.send({ type: 'image_cancel' }); }
  async uiReport(build) {
    // which interface build + which speaker this tab plays through (logged server-side)
    let sink = '';
    try { const d = await navigator.mediaDevices.enumerateDevices(); const o = d.filter((x) => x.kind === 'audiooutput'); sink = (o.find((x) => x.deviceId === (this.outputId || 'default')) || o[0] || {}).label || ''; } catch (e) {}
    if (sink && !this.outputId) sink = 'Windows default: ' + sink.replace(/^Default\s*-\s*/i, '');
    const c = this.outCtx;
    this.send({ type: 'ui', build, sink, mic: this.micLabel || (this.inputId ? this.inputId.slice(0, 12) : 'Windows default'), rate: c ? c.sampleRate : null, base_ms: c && c.baseLatency != null ? Math.round(c.baseLatency * 1000) : null,
                out_ms: c && c.outputLatency != null ? Math.round(c.outputLatency * 1000) : null, keepalive_db: this.keepAliveDb });
  }
  stop() { this.stopPlayback(40); this.send({ type: 'stop' }); }
  reset() { this.stopPlayback(0); this.send({ type: 'reset' }); }
  workMode(on) { this.send({ type: 'work_mode', on: !!on }); }
  greet() { this.send({ type: 'greet' }); }
  probe() { this.send({ type: 'probe' }); }
  applySettings(values) { this.send({ type: 'settings', values }); }
  preset(name) { this.send({ type: 'settings', preset: name }); }
  resetSettings() { this.send({ type: 'settings', reset: true }); }
  memoryOverview() { this.send({ type: 'memory_overview' }); }
  memoryChat(name) { this.send({ type: 'memory_chat', name }); }
  memoryReplace(kind, text) { this.send({ type: 'memory_replace', kind, text }); }
  memoryDelete(args) { this.send({ type: 'memory_delete', ...args }); }
  mem(op, args = {}) { this.send({ type: 'mem', op, ...args }); }   // A10.4 Memory tab
  // A7 Claude key (write-only: the key goes to Windows Credential Manager, never back to the browser)
  claudeKeySet(key) { this.send({ type: 'claude_key_set', key }); }
  claudeKeyClear() { this.send({ type: 'claude_key_clear' }); }
  claudeStatus(verify = false) { this.send({ type: 'claude_status', verify }); }
  // advisor / auto-tune
  enrollStart(round) { this.send(round == null ? { type: 'enroll_start' } : { type: 'enroll_start', round }); }
  enrollCancel() { this.send({ type: 'enroll_cancel' }); }
  voiceprintDelete() { this.send({ type: 'voiceprint_delete' }); }
  // A13 S2: accept-rate panel, recently ignored lines, That was me
  voiceStats() { this.send({ type: 'voiceprint_stats' }); }
  voiceClip(id) { this.send({ type: 'voice_clip', id }); }
  thatWasMe(id) { this.send({ type: 'that_was_me', id }); }
  learnedReset() { this.send({ type: 'voice_learned_reset' }); }
  /** ▶ an ignored line: 16-bit PCM from the server, through the chosen speakers. */
  async playClip(m) {
    if (!m || !m.pcm) return 0;
    await this.ensurePlayback();
    const ctx = this.outCtx;
    if (ctx.state === 'suspended') { try { await ctx.resume(); } catch (e) {} }
    const bin = atob(m.pcm), n = bin.length >> 1, buf = ctx.createBuffer(1, n, m.rate || 16000), ch = buf.getChannelData(0);
    for (let i = 0; i < n; i++) { let v = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8); if (v >= 32768) v -= 65536; ch[i] = v / 32768; }
    if (this._clipSrc) { try { this._clipSrc.stop(); } catch (e) {} }
    const src = ctx.createBufferSource(); src.buffer = buf; src.connect(this.outGain); src.start();
    this._clipSrc = src; src.onended = () => { if (this._clipSrc === src) this._clipSrc = null; try { src.disconnect(); } catch (e) {} };
    return buf.duration;
  }
  // ------------------------------------------------------------ A12 camera: one still per look
  /** Webcams Windows has ('' = Windows default). Names are hidden until the camera was allowed once. */
  async cameras() {
    const md = navigator.mediaDevices;
    if (!md || !md.enumerateDevices) return { list: [], hidden: true };
    const all = await md.enumerateDevices();
    const cams = all.filter((d) => d.kind === 'videoinput');
    return { list: cams.filter((d) => d.deviceId).map((d) => ({ id: d.deviceId, label: d.label || '' })), hidden: !cams.length || cams.every((d) => !d.label) };
  }
  async _openCamera(id) {
    const md = navigator.mediaDevices;
    if (!md || !md.getUserMedia) { const e = new Error('no camera API in this browser'); e.name = 'NotFoundError'; throw e; }
    const want = { width: { ideal: 1280 }, height: { ideal: 720 } };
    if (!id) return { stream: await md.getUserMedia({ video: want, audio: false }), fellBack: false };
    try { return { stream: await md.getUserMedia({ video: { ...want, deviceId: { exact: id } }, audio: false }), fellBack: false }; }
    catch (e) {
      if (e && (e.name === 'OverconstrainedError' || e.name === 'NotFoundError')) {   // picked camera unplugged → Windows default
        return { stream: await md.getUserMedia({ video: want, audio: false }), fellBack: true };
      }
      throw e;
    }
  }
  /** The server asked for one frame (turn m.turn): open → let exposure settle → grab ONE frame → close
   *  (the camera light goes off at once) → send it. Esc / talking over ORA sends look_cancel, which
   *  closes the camera mid-way. Never keeps a frame. */
  async look(m, cameraId = '') {
    this.lookCancel();
    const job = { turn: m.turn, cancelled: false, stream: null, t0: performance.now() };
    this._look = job;
    const close = () => { const st = job.stream; job.stream = null; if (st) { try { st.getTracks().forEach((t) => t.stop()); } catch (e) {} job.closedMs = Math.round(performance.now() - job.t0); this.emit('camera', { on: false, turn: m.turn }); } };
    job.close = close;
    try {
      try {                                          // first look ever: Chrome asks — tell the server to wait for the click
        const q = navigator.permissions && await navigator.permissions.query({ name: 'camera' });
        if (q && q.state === 'prompt') { this.send({ type: 'look_status', turn: m.turn, state: 'prompt' }); this.emit('camera_prompt', { turn: m.turn }); }
      } catch (e) {}
      const opened = await this._openCamera(cameraId);
      job.stream = opened.stream;
      if (job.cancelled) { close(); return; }
      this.emit('camera', { on: true, turn: m.turn });
      const openMs = Math.round(performance.now() - job.t0);
      const track = opened.stream.getVideoTracks()[0];
      const label = (track && track.label) || '';
      const f = await this._grabFrame(opened.stream, m.px || 768, m.settle_ms == null ? 700 : m.settle_ms, job);
      close();
      if (job.cancelled || !f) return;
      this.send({ type: 'look_frame', turn: m.turn, data: f.data, w: f.w, h: f.h, label, fell_back: opened.fellBack,
                  open_ms: openMs, settle_ms: f.settleMs, closed_ms: job.closedMs });
      if (opened.fellBack) this.emit('camera_fallback', { id: cameraId, label });
    } catch (e) {
      close();
      if (!job.cancelled) this.send({ type: 'look_failed', turn: m.turn, error: (e && e.name) || 'AbortError', message: String((e && e.message) || e).slice(0, 160) });
    } finally {
      close();
      if (this._look === job) this._look = null;
    }
  }
  lookCancel(m) {
    const j = this._look;
    if (!j || (m && m.turn != null && j.turn !== m.turn)) return;
    j.cancelled = true; if (j.close) j.close();
    this._look = null;
  }
  get looking() { return !!(this._look && this._look.stream); }
  /** One JPEG frame, longest side ≤ px. Waits for the first decoded frame, then settleMs for auto-exposure. */
  async _grabFrame(stream, px, settleMs, job) {
    const v = document.createElement('video');
    v.muted = true; v.playsInline = true; v.srcObject = stream;
    try {
      await v.play();
      const tw = performance.now();
      while (!v.videoWidth && performance.now() - tw < 3000) { if (job.cancelled) return null; await new Promise((r) => setTimeout(r, 30)); }
      const ts = performance.now();
      while (performance.now() - ts < settleMs) { if (job.cancelled) return null; await new Promise((r) => setTimeout(r, 50)); }
      if (job.cancelled || !v.videoWidth) { if (!v.videoWidth) { const e = new Error('the camera sent no picture'); e.name = 'AbortError'; throw e; } return null; }
      const k = Math.min(1, px / Math.max(v.videoWidth, v.videoHeight));
      const w = Math.round(v.videoWidth * k), h = Math.round(v.videoHeight * k);
      const c = document.createElement('canvas'); c.width = w; c.height = h;
      c.getContext('2d').drawImage(v, 0, 0, w, h);
      return { data: c.toDataURL('image/jpeg', 0.82), w, h, settleMs: Math.round(performance.now() - ts) };
    } finally { try { v.pause(); } catch (e) {} v.srcObject = null; }
  }
  /** Tune › Audio › Camera preview: the camera is on only while the preview is open. */
  async cameraPreview(id) {
    await this.cameraPreviewStop();
    const opened = await this._openCamera(id);
    this._camPv = opened.stream; this.emit('camera', { on: true, preview: true });
    return opened;
  }
  async cameraPreviewStop() {
    const st = this._camPv; this._camPv = null;
    if (st) { try { st.getTracks().forEach((t) => t.stop()); } catch (e) {} this.emit('camera', { on: false, preview: true }); }
  }
  watchdogRecycle() { this.send({ type: 'watchdog_recycle' }); }
  advisorRun() { this.send({ type: 'advisor_run' }); }
  advisorApply(keys) { this.send({ type: 'advisor_apply', keys: keys || null }); }
  advisorAuto(on) { this.send({ type: 'advisor_auto', on: !!on }); }
  advisorRelease(keys) { this.send({ type: 'advisor_release', keys: keys || null }); }
  presetSave(name) { this.send({ type: 'preset_save', name }); }
  presetDelete(name) { this.send({ type: 'preset_delete', name }); }
  presetApply(name) { this.send({ type: 'preset_apply', name }); }
  log(level, text) { this.send({ type: 'log', level, text }); }
}
