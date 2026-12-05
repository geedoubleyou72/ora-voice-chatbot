/*
 * Mic capture worklet.
 * Input: the browser's mic stream at the context rate (16 kHz when Chrome
 * honours the request, 44.1/48 kHz when it doesn't).
 * Output: 512-sample Int16 frames at 16 kHz, posted with the buffer
 * transferred (zero copy), plus a throttled level message for the meter.
 * Resampling (when needed) is a windowed-sinc FIR low-pass followed by
 * fractional-step decimation — no aliasing, all off the main thread.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.target = 16000;
    this.frame = 512;
    this.ratio = sampleRate / this.target;      // >1 means downsample
    this.needResample = Math.abs(this.ratio - 1) > 1e-6;
    this.out = new Int16Array(this.frame);
    this.outPos = 0;
    this.peak = 0;
    this.sumsq = 0;
    this.n = 0;
    this.lastLevel = currentTime;
    this.muted = false;
    if (this.needResample) {
      // FIR: 63 taps, cutoff 0.45 * target (7.2 kHz), Blackman window
      const taps = 63, fc = 0.45 * this.target / sampleRate;
      this.fir = new Float32Array(taps);
      const m = (taps - 1) / 2;
      let sum = 0;
      for (let i = 0; i < taps; i++) {
        const x = i - m;
        const sinc = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
        const w = 0.42 - 0.5 * Math.cos(2 * Math.PI * i / (taps - 1)) + 0.08 * Math.cos(4 * Math.PI * i / (taps - 1));
        this.fir[i] = sinc * w;
        sum += this.fir[i];
      }
      for (let i = 0; i < taps; i++) this.fir[i] /= sum;
      this.hist = new Float32Array(taps);       // circular history
      this.hpos = 0;
      this.phase = 0;                            // fractional read position
    }
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === 'mute') this.muted = !!e.data.on;
    };
  }

  pushSample(v) {
    const s = v <= -1 ? -32768 : v >= 1 ? 32767 : (v * 32767) | 0;
    this.out[this.outPos++] = s;
    const a = v < 0 ? -v : v;
    if (a > this.peak) this.peak = a;
    this.sumsq += v * v; this.n++;
    if (this.outPos === this.frame) {
      if (!this.muted) {
        const buf = this.out.buffer;
        this.port.postMessage({ type: 'frame', buf }, [buf]);
        this.out = new Int16Array(this.frame);
      }
      this.outPos = 0;
    }
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    if (!this.needResample) {
      for (let i = 0; i < ch.length; i++) this.pushSample(ch[i]);
    } else {
      const taps = this.fir.length;
      for (let i = 0; i < ch.length; i++) {
        this.hist[this.hpos] = ch[i];
        this.hpos = (this.hpos + 1) % taps;
        this.phase += 1;
        while (this.phase >= this.ratio) {
          this.phase -= this.ratio;
          // filtered value at the current position
          let acc = 0, idx = this.hpos;
          for (let k = 0; k < taps; k++) {
            idx = idx === 0 ? taps - 1 : idx - 1;
            acc += this.hist[idx] * this.fir[k];
          }
          this.pushSample(acc);
        }
      }
    }
    if (currentTime - this.lastLevel >= 0.05 && this.n > 0) {
      this.port.postMessage({ type: 'level', peak: this.peak, rms: Math.sqrt(this.sumsq / this.n) });
      this.peak = 0; this.sumsq = 0; this.n = 0;
      this.lastLevel = currentTime;
    }
    return true;
  }
}
registerProcessor('ora-capture', CaptureProcessor);
