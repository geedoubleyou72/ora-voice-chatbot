import { $, clamp, fmtMs, fmtS, icon, qsa } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { audioDev } from '/static/js/panes/audio.js';
import { engine, inputMeter } from '/static/js/core.js';
import { imageCards, transcript, workMode } from '/static/js/transcript.js';
import { interviewUI } from '/static/js/panes/memory.js';
import { toasts } from '/static/js/notify.js';
import { turnClock } from '/static/js/clock.js';
// ============================================================================
// RAIL — state word + glyph, meters, latency track, readout
// ============================================================================
export const rail = {
  el: null, base: 'connecting',
  init() { this.el = $('rail'); const env = $('env'); env.innerHTML = Array.from({ length: 48 }, () => '<i style="--h:0"></i>').join(''); this.refresh(); },
  setState(state, word, sub) { this.el.dataset.state = state; $('rword').textContent = word; if (sub != null) $('rsub').textContent = sub; },
  setSub(sub) { $('rsub').textContent = sub; },
  refresh() {
    if (!this.el) return;
    const h = app.health, s = app.state;
    const llmDown = h && h.llm && h.llm.ok === false;
    const ttsDown = h && h.tts && (h.tts.alive === false || (h.tts.ready === false && (h.tts.restarts || 0) > 0));
    const lastSub = app.lastTurn && app.lastTurn.first_audio_ms != null ? `last turn ${(app.lastTurn.first_audio_ms / 1000).toFixed(2)} s to first word` : (engine.micOn ? 'listening on' : 'listening off');
    if (!app.connected) return this.setState('connecting', app.started ? 'Reconnecting' : 'Connecting', 'waiting for the server');
    if (['thinking', 'speaking'].includes(s)) { this.el.dataset.state = s; $('rword').textContent = s === 'thinking' ? 'Thinking' : 'Speaking'; return; }
    if (llmDown) return this.setState('error', 'Brain offline', `${(h.llm && h.llm.backend) || 'LM Studio'} not answering · retrying`);
    if (ttsDown) return this.setState('warn', 'Voice restarting', `worker restart ${h.tts.restarts || ''} · text replies continue`);
    if (s === 'painting') return this.setState('painting', 'Painting', imageCards.railSub());
    if (s === 'listening') return this.setState('listening', 'Listening', `end of turn after ${app.values.silence_ms || 400} ms of silence`);
    if (s === 'sleeping') return this.setState('sleeping', 'Sleeping', `say “${app.values.wake_phrase || 'the wake phrase'}” to wake`);
    if (app.firstRun) return this.setState('idle', 'Idle', 'microphone not granted');
    this.setState('idle', 'Idle', lastSub);
  },
  segments(stt, tok, aud, live, nolerp) {
    const px = (ms) => clamp(ms / 16, 0, 100);
    const a = px(stt), b = px(stt + tok), c = px(stt + tok + aud);
    const set = (id, l, w, isLive) => { const e = $(id); e.style.setProperty('--l', l + '%'); e.style.setProperty('--w', Math.max(0, w) + '%'); e.classList.toggle('live', !!isLive); e.classList.toggle('nolerp', !!nolerp); };
    set('s-stt', 0, a, live === 'stt'); set('s-tok', a, b - a, live === 'tok'); set('s-aud', b, c - b, live === 'aud');
  },
  stopLive() { qsa('.seg.live').forEach((s) => s.classList.remove('live')); },
  readout({ stt, tok, aud, total, rtf }) {
    $('r-stt').textContent = fmtMs(stt); $('r-tok').textContent = fmtMs(tok); $('r-aud').textContent = fmtMs(aud);
    $('r-aud').classList.toggle('over', aud != null && aud > 1000);
    if (total !== undefined) $('r-tot').textContent = fmtS(total);
    if (rtf !== undefined) $('r-rtf').textContent = rtf == null ? '—' : (+rtf).toFixed(2);
  },
};

export const meters = {
  envIdx: 0,
  mic(peak) { const v = clamp(Math.round(peak * 140), 0, 100); $('m-mic').style.setProperty('--v', v + '%'); $('m-mic').classList.toggle('hot', v > 8);
    if (app.state === 'listening') { const bars = $('env').children; bars[this.envIdx % bars.length].style.setProperty('--h', Math.round(v * .9)); this.envIdx++; } },
  vad(p) { const v = clamp(Math.round(p * 100), 0, 100); $('m-vad').style.setProperty('--v', v + '%'); },
  out(rms) { const v = clamp(Math.round(rms * 300), 0, 100); $('m-out').style.setProperty('--v', v + '%'); $('m-out').classList.toggle('hot', v > 4); },
  tick(th) { $('vad-tick').style.setProperty('--t', clamp(th * 100, 0, 100) + '%'); if (inputMeter) inputMeter.setThreshold(th); },
};

// ============================================================================
// TRANSPORT — Listen / Stop / New / composer / push-to-talk
// ============================================================================
export const transport = {
  ptt: false, pttRelease: null,
  init() {
    $('listen').onclick = () => this.toggleMic();
    $('stop').onclick = () => this.stop();
    $('new').onclick = () => this.reset();
    $('work').onclick = () => workMode.toggle();
    $('look-cam').onclick = () => this.look('camera');
    $('look-scr').onclick = () => this.look('screen');
    $('send').onclick = () => this.send();
    $('composer').addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.send(); } });
  },
  setMicUi(on) { const b = $('listen'); b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); b.innerHTML = `${icon('mic', 'i')}${on ? 'Listening' : 'Listen'} <kbd>L</kbd>`; if (inputMeter) inputMeter.decorate(); },
  async toggleMic() {
    if (engine.micOn) { clearTimeout(this.pttRelease); await engine.stopMic(); return; }
    await this.startMic();
    if (engine.micOn && !app.greeted && (app.values.greeting || interviewUI.due())) {   // A10.2b: the interview replaces the greeting
      app.greeted = true;
      await engine.primeOutput(app.values.greeting_pause_ms ?? 600);
      if (engine.micOn) engine.greet();
    }
  },
  async startMic() {
    const b = $('listen'); b.classList.add('busy');
    try { await audioDev.stopCheck(); await engine.startMic(); if (engine.micOn) await audioDev.afterGrant(); }
    catch (e) {
      const denied = /denied|NotAllowed|Permission/i.test(String(e && (e.name + ' ' + e.message)));
      toasts.show('err', denied ? 'Microphone blocked' : 'Microphone unavailable',
        denied ? 'Chrome is blocking the microphone for this page. Click the camera/mic icon in the address bar, allow it, then press Listen again.' : 'No input device answered. Check the mic is plugged in and selected in Windows sound settings, then press Listen again.',
        { detail: String(e && (e.name + ': ' + e.message)) });
      engine.log('error', 'mic: ' + String(e && e.message));
    }
    b.classList.remove('busy');
  },
  stop() { engine.stop(); rail.stopLive(); turnClock.end(); meters.out(0); },
  reset() { engine.reset(); },
  // A12: the buttons send the same line you could say ("What do you see?") — one path for both
  look(src) { if ($('look-cam').disabled) return; this.sayText(src === 'screen' ? "What's on my screen?" : 'What do you see?'); },
  lookUi() {
    const h = app.health, off = (app.values && app.values.vision_enabled === false) || workMode.on;
    const blind = !!(h && h.llm && h.llm.model_type === 'llm');
    for (const id of ['look-cam', 'look-scr']) {
      const b = $(id); if (!b) continue;
      b.hidden = off;
      b.classList.toggle('blind', blind);
      b.title = blind ? `${(h.llm && h.llm.model) || 'The loaded model'} can’t see pictures — switch to Qwen 3.5 9B in ${(h.llm && h.llm.backend) || 'LM Studio'}`
        : id === 'look-cam' ? 'ORA looks through your camera (one picture, then the camera is off)' : 'ORA looks at the screen your mouse is on (one picture)';
    }
  },
  lookBusy(m) { const b = $('look-cam'); if (b && !m.preview) b.classList.toggle('busy', !!m.on); },
  send() {
    const inp = $('composer'); const t = inp.value.trim(); if (!t || inp.disabled) return;
    inp.value = '';
    this.sayText(t);
  },
  sayText(t) {
    transcript.user('typed', t);
    app.pendingTyped = { t0: performance.now(), text: t };
    app.ora = null;
    engine.say(t);
  },
  pttDown() {
    if (this.ptt) return;
    clearTimeout(this.pttRelease);
    if (engine.micOn) { this.ptt = 'already'; return; }
    this.ptt = true; this.startMic().then(() => { if (engine.micOn) rail.setSub('push-to-talk · release Space to send'); });
  },
  pttUp() {
    if (!this.ptt) return;
    const was = this.ptt; this.ptt = false;
    if (was === 'already') return;
    // the server ends an utterance on trailing silence; keep the mic open long enough for that to fire
    const hold = (app.values.silence_ms || 400) + 300;
    rail.setSub('finishing…');
    this.pttRelease = setTimeout(() => { if (!this.ptt && engine.micOn) engine.stopMic(); }, hold);
  },
};
