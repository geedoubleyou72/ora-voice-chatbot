import { $ } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { fetchStatus } from '/static/js/core.js';
// ============================================================================
// SPLASH — polls /api/status every 500 ms; the boot rail becomes the Turn Rail
// ============================================================================
export const STAGES = [
  ['voice', 'loading voice', 'Starting the voice worker…'],
  ['ears', 'loading ears', 'Loading ears… Silero, then Whisper'],
  ['warm', 'warming voice', 'Warming the voice… first render'],
  ['llm', 'starting the brain', 'Starting the brain… loading the model'],
];
export const splash = {
  idx: -1, t0: performance.now(), stageAt: {}, timer: null, tick: null, done: false, lastStatus: null,
  start() {
    this.tick = setInterval(() => { $('stage-t').textContent = ((performance.now() - this.t0) / 1000).toFixed(1) + ' s'; }, 100);
    const poll = async () => {
      let st;
      try { st = await fetchStatus(); } catch (e) { st = { ready: false, stage: 'starting', error: '', unreachable: true }; }
      this.apply(st);
      if (!this.done) this.timer = setTimeout(poll, 500);
    };
    poll();
    $('boot-retry').onclick = () => location.reload();
    $('boot-details').onclick = () => { const f = $('boot-fail'); f.classList.toggle('detail-on'); $('boot-details').textContent = f.classList.contains('detail-on') ? 'Hide details' : 'Show details'; };
    $('boot-cont').onclick = () => this.finish(this.lastStatus);
  },
  apply(st) {
    this.lastStatus = st;
    if (st.version) $('splash-v').textContent = 'v' + st.version + (st.stage === 'ready' ? '' : ' · ' + (st.stage || 'starting'));
    const stageIdx = st.ready || st.stage === 'ready' ? STAGES.length : Math.max(-1, STAGES.findIndex((s) => s[1] === st.stage));
    const elapsed = st.elapsed_s != null ? st.elapsed_s : (performance.now() - this.t0) / 1000;
    if (st.unreachable) { $('stage-txt').textContent = 'Waiting for the server…'; }
    for (let i = 0; i < STAGES.length; i++) {
      const [k] = STAGES[i];
      const b = $('b-' + k), l = $('l-' + k);
      if (i < stageIdx) {
        if (!b.classList.contains('done')) {
          b.className = 'done'; b.style.setProperty('--p', '100%'); l.className = 'done';
          const at = this.stageAt[k] ?? this.stageAt.start ?? 0;
          $('t-' + k).textContent = (Math.max(0, elapsed - at)).toFixed(1) + ' s';
        }
      } else if (i === stageIdx) {
        if (!b.classList.contains('live')) { b.className = 'live'; b.style.setProperty('--p', '100%'); l.className = 'live'; this.stageAt[k] = elapsed; }
        $('stage-txt').textContent = STAGES[i][2];
      }
    }
    if (st.stage === 'starting' && !st.unreachable) { $('stage-txt').textContent = 'Starting…'; this.stageAt.start = elapsed; }
    if (st.error) {
      const liveKey = stageIdx >= 0 && stageIdx < STAGES.length ? STAGES[stageIdx][0] : (st.stage === 'failed' ? 'llm' : null);
      if (liveKey) { $('b-' + liveKey).className = 'failed'; $('l-' + liveKey).className = 'failed'; $('t-' + liveKey).textContent = 'failed'; }
      this.fail(st);
      if (st.ready) $('boot-cont').hidden = false;
      return;
    }
    if (st.ready) {
      $('stage-txt').textContent = 'Ready' + (st.boot_s != null ? ` in ${st.boot_s} s` : '');
      $('stage-t').textContent = (st.boot_s != null ? st.boot_s.toFixed(1) : elapsed.toFixed(1)) + ' s';
      this.finish(st);
    }
  },
  fail(st) {
    const raw = String(st.error || '');
    const cut = raw.indexOf(':');
    const title = cut > 0 ? raw.slice(0, cut).trim() : raw.slice(0, 80);
    const cause = cut > 0 ? raw.slice(cut + 1).trim() : '';
    let next = 'Check the log for the cause, then relaunch ORA.';
    if (/voice/i.test(title)) next = 'The speech voice could not load. Check the GPU is free and the voice files are in place, then relaunch. Ears and the brain may still be fine.';
    if (/LM Studio/i.test(raw)) next = 'Start the server in LM Studio and load a model, then retry.';
    else if (/Ollama/i.test(raw)) next = 'ORA couldn’t start Ollama. Check Tune › Advanced › Ollama program path (or start Ollama yourself), then retry.';
    $('boot-fail-title').textContent = title || 'Startup failed';
    $('boot-fail-text').textContent = next;
    $('boot-fail-detail').textContent = cause || raw;
    $('stage-txt').textContent = 'Startup stopped';
    $('boot-fail').classList.add('on');
    clearInterval(this.tick);
  },
  finish(st) {
    if (this.done) return;
    this.done = true; clearTimeout(this.timer); clearInterval(this.tick);
    // let the reveal land before it fades (page painted long ago; this is showmanship, not waiting)
    const minShow = 1100, wait = Math.max(0, minShow - (performance.now() - this.t0)) + 300;
    setTimeout(() => {
      app.start(st);
      const sp = $('splash'); sp.classList.add('out');
      setTimeout(() => { sp.hidden = true; }, 360);
    }, wait);
  },
};
