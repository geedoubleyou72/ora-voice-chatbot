import { app } from '/static/js/bus.js';
import { rail } from '/static/js/transport.js';
// ============================================================================
// TURN CLOCK — local timing that fills the rail live, corrected by `metrics`
// ============================================================================
export const turnClock = {
  cur: null, raf: null,
  begin(turnId) {
    const now = performance.now();
    const typed = app.pendingTyped && now - app.pendingTyped.t0 < 15000 ? app.pendingTyped : null;
    this.cur = { id: turnId, source: typed ? 'typed' : 'voice', t0: typed ? typed.t0 : now, stt: typed ? 0 : null, ttft: null, aud: null, done: false };
    app.pendingTyped = null;
    rail.setState('thinking', 'Thinking', typed ? 'first token pending' : 'transcribing…');
    this.run();
  },
  stt(m) {
    if (!this.cur || this.cur.id !== m.turn) this.begin(m.turn);
    this.cur.stt = m.ms || 0; this.cur.t0 = performance.now() - this.cur.stt;   // re-anchor: elapsed now equals stt_ms
    rail.setSub('first token pending');
  },
  token(m) {
    if (!this.cur || this.cur.id !== m.turn) { this.begin(m.turn); if (this.cur.stt == null) this.cur.stt = 0; }
    if (this.cur.ttft == null) { this.cur.ttft = performance.now() - this.cur.t0; if (this.cur.stt == null) this.cur.stt = 0; }
  },
  firstAudio() { if (this.cur && this.cur.aud == null) { this.cur.aud = performance.now() - this.cur.t0; if (this.cur.ttft == null) this.cur.ttft = this.cur.aud; } },
  run() {
    cancelAnimationFrame(this.raf);
    const step = () => {
      const c = this.cur; if (!c || c.done) return;
      const el = performance.now() - c.t0;
      let stt, tok, aud, live;
      if (c.stt == null) { stt = el; tok = 0; aud = 0; live = 'stt'; }
      else if (c.ttft == null) { stt = c.stt; tok = Math.max(0, el - c.stt); aud = 0; live = 'tok'; }
      else if (c.aud == null) { stt = c.stt; tok = c.ttft - c.stt; aud = Math.max(0, el - c.ttft); live = 'aud'; }
      else { stt = c.stt; tok = c.ttft - c.stt; aud = c.aud - c.ttft; live = null; }
      rail.segments(stt, tok, aud, live, true);
      rail.readout({ stt: c.source === 'typed' ? null : stt, tok: c.ttft == null ? null : c.ttft, aud: c.aud == null ? null : c.aud });
      this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  },
  metrics(m) {
    const c = this.cur; if (c) c.done = true; cancelAnimationFrame(this.raf);
    const stt = m.stt_ms || 0, ttft = m.ttft_ms ?? stt, aud = m.first_audio_ms ?? ttft;
    rail.segments(stt, Math.max(0, ttft - stt), Math.max(0, aud - ttft), null, false);
    rail.readout({ stt: m.stt_ms, tok: m.ttft_ms, aud: m.first_audio_ms, total: m.total_ms, rtf: m.rtf });
    app.lastTurn = m;
    rail.stopLive();
  },
  cancel() { const c = this.cur; if (c) c.done = true; cancelAnimationFrame(this.raf); rail.stopLive(); },
  end() { const c = this.cur; if (c && !c.done) { c.done = true; cancelAnimationFrame(this.raf); rail.stopLive(); } },
};
