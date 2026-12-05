/*
 * Playback worklet: one ring buffer, no per-chunk AudioBufferSourceNodes,
 * so clause boundaries are seamless and a barge-in is a 40 ms gain ramp
 * followed by a buffer clear — never a click.
 *
 * Messages in:
 *   {type:'push',  turn, seq, pcm: Int16Array, rate}   audio for a turn
 *   {type:'end',   turn}                                server has no more audio for the turn
 *   {type:'flush', rampMs}                              stop now (barge-in / stop button)
 *   {type:'config', prebufferMs, maxPrebufferMs, stepMs}
 *   {type:'session'}  — new server session (hello): turn numbers restart at 1, so forget
 *                       the old turn / dead / hold markers or every new turn is dropped as stale (O4 #1)
 *   {type:'hold', turn}  — a planned pause follows (waiting on Claude): the next dry-out is
 *                          not an underrun, doesn't grow the prebuffer, counts as heldMs
 * Messages out:
 *   {type:'started', turn, waitedMs}
 *   {type:'underrun', turn, count, prebufferMs}
 *   {type:'ended', turn, underruns, playedS, chunks}
 *   {type:'level', rms}                                  ~20 Hz while playing
 */
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.cap = sampleRate * 60;                 // 60 s ring
    this.ring = new Float32Array(this.cap);
    this.w = 0; this.r = 0; this.avail = 0;     // in context-rate samples
    this.turn = 0;
    this.state = 'idle';                        // idle | buffering | playing | draining
    this.ended = false;
    this.prebuffer = Math.round(sampleRate * 0.2);
    this.maxPrebuffer = Math.round(sampleRate * 0.9);
    this.step = Math.round(sampleRate * 0.12);
    this.underruns = 0;
    this.chunks = 0;
    this.played = 0;
    this.gain = 1; this.gainTarget = 1; this.gainStep = 0;
    this.flushing = false;
    this.keepAmp = 1e-3; this.kaPhase = 0;    // keep-alive: 40 Hz at -60 dBFS (set by config)
    this.firstPushT = 0;
    this.lastLevel = 0;
    this.dead = -1;                             // turn flushed by cancel: drop its late audio
    this.gapStart = 0; this.gapMs = 0; this.peak = 0;
    this.holdTurn = -1; this.holdStart = 0; this.heldMs = 0;
    this.port.onmessage = (e) => this.onMessage(e.data);
  }

  reset(turn) {
    this.turn = turn; this.w = 0; this.r = 0; this.avail = 0;
    this.state = 'idle'; this.ended = false; this.underruns = 0;
    this.chunks = 0; this.played = 0; this.firstPushT = 0;
    this.gapStart = 0; this.gapMs = 0; this.peak = 0;
    this.holdStart = 0; this.heldMs = 0;
  }

  onMessage(m) {
    if (!m) return;
    if (m.type === 'config') {
      if (m.prebufferMs != null) this.prebuffer = Math.round(sampleRate * m.prebufferMs / 1000);
      if (m.maxPrebufferMs != null) this.maxPrebuffer = Math.round(sampleRate * m.maxPrebufferMs / 1000);
      if (m.stepMs != null) this.step = Math.round(sampleRate * m.stepMs / 1000);
      if (m.keepAliveDb != null) this.keepAmp = m.keepAliveDb <= -96 ? 0 : Math.pow(10, m.keepAliveDb / 20);
      this.basePrebuffer = this.prebuffer;
    } else if (m.type === 'push') {
      if (m.turn === this.dead) return;           // cancelled turn — never resurrect it
      if (m.turn !== this.turn) {
        if (m.turn < this.turn) return;           // stale
        this.reset(m.turn);
        this.gain = 1; this.gainTarget = 1; this.gainStep = 0; this.flushing = false;
      }
      if (this.state === 'idle') { this.state = 'buffering'; this.firstPushT = currentTime; }
      this.append(m.pcm, m.rate || 24000);
      this.chunks++;
    } else if (m.type === 'session') {
      this.reset(0); this.state = 'idle';
      this.dead = -1; this.holdTurn = -1;
      this.gain = 1; this.gainTarget = 1; this.gainStep = 0; this.flushing = false;
    } else if (m.type === 'hold') {
      this.holdTurn = m.turn;
    } else if (m.type === 'end') {
      if (m.turn === this.turn) this.ended = true;
      if (this.state === 'buffering') this.start();
      if (this.state === 'idle' && m.turn === this.turn) this.finish();
    } else if (m.type === 'flush') {
      const ms = m.rampMs == null ? 40 : m.rampMs;
      this.dead = this.turn;
      if (this.state === 'playing' || this.state === 'draining') {
        this.gainTarget = 0;
        this.gainStep = ms > 0 ? 1 / (sampleRate * ms / 1000) : 1;
        this.flushing = true;
      } else {
        this.reset(this.turn); this.state = 'idle';
      }
    }
  }

  append(pcm, rate) {
    const ratio = rate / sampleRate;           // source samples per output sample
    const n = ratio === 1 ? pcm.length : Math.floor(pcm.length / ratio);
    if (this.avail + n > this.cap) return;      // ring full — drop (never happens at real speeds)
    if (ratio === 1) {
      for (let i = 0; i < n; i++) {
        this.ring[this.w] = pcm[i] / 32768;
        this.w = this.w + 1 === this.cap ? 0 : this.w + 1;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const p = i * ratio, k = Math.floor(p), f = p - k;
        const a = pcm[k] / 32768, b = (k + 1 < pcm.length ? pcm[k + 1] : pcm[k]) / 32768;
        this.ring[this.w] = a + (b - a) * f;
        this.w = this.w + 1 === this.cap ? 0 : this.w + 1;
      }
    }
    this.avail += n;
  }

  start() {
    if (this.gapStart) { this.gapMs += Math.round((currentTime - this.gapStart) * 1000); this.gapStart = 0; }
    if (this.holdStart) { this.heldMs += Math.round((currentTime - this.holdStart) * 1000); this.holdStart = 0; }
    this.state = 'playing';
    this.port.postMessage({ type: 'started', turn: this.turn, waitedMs: Math.round((currentTime - this.firstPushT) * 1000) });
  }

  finish() {
    const rec = { type: 'ended', turn: this.turn, underruns: this.underruns,
                  playedS: +(this.played / sampleRate).toFixed(2), chunks: this.chunks,
                  gapMs: this.gapMs, heldMs: this.heldMs, peak: +this.peak.toFixed(3), prebufferMs: Math.round(this.prebuffer / sampleRate * 1000) };
    this.state = 'idle'; this.avail = 0; this.r = this.w; this.ended = false;
    this.port.postMessage(rec);
    // decay the prebuffer back toward base after a clean turn
    if (this.basePrebuffer && this.prebuffer > this.basePrebuffer) {
      this.prebuffer = Math.max(this.basePrebuffer, this.prebuffer - (this.step >> 1));
    }
  }

  process(inputs, outputs) {
    const out = outputs[0][0];
    const n = out.length;
    if (this.state === 'buffering' && this.avail >= this.prebuffer) this.start();
    if (this.state !== 'playing') {
      // keep-alive: a 40 Hz hum at -60 dBFS (inaudible) instead of silence, so
      // HDMI/USB/Bluetooth outputs and powered speakers never doze between replies
      // and eat the first word on wake. The old ±1 LSB (-90 dB) could be rounded
      // to digital silence by the Windows mixer (first word still cut, 2026-10-07).
      const a = this.keepAmp, d = 2 * Math.PI * 40 / sampleRate;
      for (let i = 0; i < n; i++) { out[i] = a * Math.sin(this.kaPhase); this.kaPhase += d; }
      if (this.kaPhase > 1e6) this.kaPhase %= 2 * Math.PI;
      return true;
    }

    let sumsq = 0;
    for (let i = 0; i < n; i++) {
      if (this.avail > 0) {
        let v = this.ring[this.r] * this.gain;
        this.r = this.r + 1 === this.cap ? 0 : this.r + 1;
        this.avail--; this.played++;
        out[i] = v; sumsq += v * v;
        const av = v < 0 ? -v : v; if (av > this.peak) this.peak = av;
      } else {
        out[i] = 0;
      }
      if (this.gainStep) {
        if (this.gain > this.gainTarget) this.gain = Math.max(this.gainTarget, this.gain - this.gainStep);
        else if (this.gain < this.gainTarget) this.gain = Math.min(this.gainTarget, this.gain + this.gainStep);
        if (this.gain === this.gainTarget) {
          this.gainStep = 0;
          if (this.flushing) {              // ramp done: clear everything
            this.flushing = false;
            const t = this.turn;
            this.reset(t); this.state = 'idle';
            this.gain = 1; this.gainTarget = 1;
            out.fill(0, i + 1);
            this.port.postMessage({ type: 'flushed', turn: t });
            return true;
          }
        }
      }
    }

    if (currentTime - this.lastLevel >= 0.05) {
      this.lastLevel = currentTime;
      this.port.postMessage({ type: 'level', rms: Math.sqrt(sumsq / n) });
    }

    if (this.avail === 0) {
      if (this.ended) {
        this.finish();
      } else if (this.holdTurn === this.turn) {
        // planned pause (ORA said a filler and is waiting on Claude) — not a glitch
        this.holdTurn = -1; this.state = 'buffering'; this.holdStart = currentTime;
      } else {
        // underrun: pause, grow the prebuffer, wait for more
        this.underruns++;
        this.prebuffer = Math.min(this.maxPrebuffer, this.prebuffer + this.step);
        this.state = 'buffering'; this.gapStart = currentTime;
        this.port.postMessage({ type: 'underrun', turn: this.turn, count: this.underruns,
                                prebufferMs: Math.round(this.prebuffer / sampleRate * 1000) });
      }
    }
    return true;
  }
}
registerProcessor('ora-playback', PlaybackProcessor);
