import { $, esc, icon, qs } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { matchDevice } from '/static/engine.js';
import { toasts } from '/static/js/notify.js';
// ============================================================================
// AUDIO DEVICES (A9) — Tune › Audio: mic + speakers, level, test tone, fallback
// The browser owns the devices; settings.json remembers id + name so a choice
// survives a restart and a Windows re-number. '' = Windows default.
// ============================================================================
export const audioDev = {
  list: { inputs: [], outputs: [], hidden: true, defaultInput: '', defaultOutput: '', sink: 'context' },
  wired: false, checking: false, checkTimer: 0, lvlTimer: 0, missingNow: { input: '', output: '' }, busy: Promise.resolve(),
  want(kind) { return { id: app.values[`audio_${kind}_id`] || '', label: app.values[`audio_${kind}_label`] || '' }; },
  nameOf(kind, id) { const l = kind === 'input' ? this.list.inputs : this.list.outputs; const d = id && l.find((x) => x.id === id); return d ? d.label : ''; },
  defName(kind) { const n = kind === 'input' ? this.list.defaultInput : this.list.defaultOutput; return n ? `Windows default — ${n}` : 'Windows default'; },
  rows() {
    const mk = (id, html) => { const r = document.createElement('div'); r.className = 'row au-row'; r.id = id; r.innerHTML = html; return r; };
    const rin = mk('au-in', `<div class="lab"><b>Microphone</b><small id="au-in-sub">—</small></div><div class="au-acts"><select class="sel" id="au-in-sel" aria-label="Microphone"></select></div>`);
    const rlv = mk('au-lvl', `<div class="lab"><b>Mic level</b><small id="au-lvl-sub">Press Check and talk — the bar should move.</small></div><div class="au-acts"><div class="mtr au-mtr" id="au-mtr" role="meter" aria-label="Microphone level" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><i></i></div><button class="btn sm ghost" id="au-check">Check</button></div>`);
    const rout = mk('au-out', `<div class="lab"><b>Speakers</b><small id="au-out-sub">—</small></div><div class="au-acts"><select class="sel" id="au-out-sel" aria-label="Speakers"></select><button class="btn sm ghost" id="au-tone" title="Play a short tone on these speakers">${icon('volume', 'i s')}Test</button></div>`);
    const rcam = mk('au-cam', `<div class="lab"><b>Camera</b><small id="au-cam-sub">Used only when ORA looks — on for about a second, then off.</small></div><div class="au-acts"><select class="sel" id="au-cam-sel" aria-label="Camera"></select><button class="btn sm ghost" id="au-cam-pv" aria-pressed="false" title="Show the camera here (it stays on only while the preview is open)">${icon('eye', 'i s')}Preview</button></div><video id="au-cam-video" class="au-cam-video" muted playsinline hidden></video>`);
    qs('#au-cam-sel', rcam).onchange = (e) => this.pickCamera(e.target.value);
    qs('#au-cam-pv', rcam).onclick = () => (this.camPv ? this.stopCamPreview() : this.camPreview());
    qs('#au-in-sel', rin).onchange = (e) => this.pick('input', e.target.value);
    qs('#au-out-sel', rout).onchange = (e) => this.pick('output', e.target.value);
    qs('#au-check', rlv).onclick = () => (this.checking ? this.stopCheck() : this.startCheck());
    qs('#au-tone', rout).onclick = () => this.tone();
    return [rin, rlv, rout, rcam];
  },
  // ---- A12 camera: the tab opens it only for one frame per look (or while Preview is open)
  cams: { list: [], hidden: true }, camPv: false, camTimer: 0, camMissing: '',
  async refreshCams() { try { this.cams = await engine.cameras(); } catch (e) { this.cams = { list: [], hidden: true }; } this.renderCam(); return this.cams; },
  /** The camera to open for a look: the saved one (re-matched by name if Windows re-numbered it), else ''. */
  cameraId() {
    const id = app.values.camera_id || '', label = app.values.camera_label || '';
    if (!id && !label) return '';
    if (this.cams.hidden || !this.cams.list.length) return id;   // names hidden until allowed once — try the saved id
    const m = matchDevice(this.cams.list, id, label);
    if (m.how === 'label' && m.id) { this.saveCam(m.id, m.label); return m.id; }
    if (m.how === 'missing') {
      if (this.camMissing !== (label || id)) { this.camMissing = label || id; toasts.show('warn', 'Camera not found', `“${label || 'The saved camera'}” isn’t connected — ORA used the Windows default camera. Pick another in Tune › Audio.`, { actions: [{ label: 'Open Tune › Audio', cls: 'ghost', keep: true, run: () => this.reveal('au-cam') }] }); }
      return '';
    }
    this.camMissing = '';
    return m.id || id;
  },
  saveCam(id, label) { const v = { camera_id: id, camera_label: label }; Object.assign(app.values, v); engine.applySettings(v); },
  async pickCamera(id) {
    const d = this.cams.list.find((x) => x.id === id);
    this.saveCam(id, d ? d.label : ''); this.camMissing = '';
    engine.log('info', `vision: camera → ${d && d.label ? `"${d.label}"` : 'Windows default'}`);
    if (this.camPv) await this.camPreview();
    this.renderCam();
  },
  async camPreview() {
    try {
      const r = await engine.cameraPreview(this.cameraId());
      const v = $('au-cam-video'); if (v) { v.srcObject = r.stream; v.hidden = false; try { await v.play(); } catch (e) {} }
      this.camPv = true;
      clearTimeout(this.camTimer); this.camTimer = setTimeout(() => this.stopCamPreview(), 20000);
      if (this.cams.hidden) await this.refreshCams();
    } catch (e) {
      const denied = /NotAllowed|Security|denied/i.test(String(e && (e.name + ' ' + e.message)));
      toasts.show('err', denied ? 'Camera blocked' : 'Camera unavailable', denied ? 'Chrome is blocking the camera for this page. Click the camera icon in the address bar and allow it.' : 'That camera didn’t answer — another app may have it. Pick another or close the other app.', { detail: String(e && (e.name + ': ' + e.message)) });
      engine.log('error', 'vision: camera preview failed: ' + String(e && (e.name + ' ' + e.message)));
    }
    this.renderCam();
  },
  async stopCamPreview() {
    clearTimeout(this.camTimer);
    const v = $('au-cam-video'); if (v) { try { v.pause(); } catch (e) {} v.srcObject = null; v.hidden = true; }
    if (this.camPv) { this.camPv = false; await engine.cameraPreviewStop(); }
    this.renderCam();
  },
  renderCam() {
    const sel = $('au-cam-sel'); if (!sel) return;
    const C = this.cams, id = app.values.camera_id || '', label = app.values.camera_label || '';
    const opts = ['<option value="">Windows default camera</option>'].concat(C.list.map((d) => `<option value="${esc(d.id)}">${esc(d.label || 'Unnamed camera')}</option>`));
    if (C.hidden) opts.push('<option value="" disabled>Press Preview once to see your cameras</option>');
    if (id && !C.list.some((d) => d.id === id) && C.hidden) opts.push(`<option value="${esc(id)}">${esc(label || 'Saved camera')}</option>`);
    sel.innerHTML = opts.join('');
    sel.value = id; if (sel.value !== id) sel.value = '';
    const b = $('au-cam-pv'); if (b) { b.setAttribute('aria-pressed', String(this.camPv)); b.lastChild.textContent = this.camPv ? 'Stop' : 'Preview'; }
    const sub = $('au-cam-sub');
    if (sub) sub.textContent = this.camPv ? 'Preview on — the camera stays on only while this is open (20 s).'
      : this.camMissing ? `“${label || 'Saved camera'}” not connected — looks use the Windows default.`
      : app.values.vision_enabled === false ? 'Vision is off (Tune › Brain).'
      : 'Used only when ORA looks — on for about a second, then off.';
    if (sub) sub.classList.toggle('bad', !!this.camMissing);
  },
  async init() {
    if (!this.wired) {
      this.wired = true;
      if (engine.watchDevices) engine.watchDevices();
      engine.on('devicechange', () => this.run(() => this.refresh().then(() => this.resolve('change'))).then(() => this.refreshCams()));
      engine.on('device_fallback', (m) => this.run(() => this.fallback(m)));
      engine.on('input_changed', () => this.render());
      engine.on('mic', () => { this.render(); this.meterLoop(); });
    }
    await this.run(async () => { await this.refresh(); await this.resolve('boot'); });
    await this.refreshCams();
  },
  run(fn) { this.busy = this.busy.then(fn).catch((e) => engine.log('error', 'audio: ' + String(e && e.message || e))); return this.busy; },   // one device change at a time
  async refresh() {
    try { this.list = await engine.devices(); } catch (e) { this.list = { ...this.list, inputs: [], outputs: [], hidden: true }; }
    this.render();
    return this.list;
  },
  // Match the saved choice to what Windows has now; apply it, or fall back to the default with a notice.
  async resolve(why) {
    for (const kind of ['input', 'output']) {
      const w = this.want(kind);
      if (!w.id && !w.label) { this.missingNow[kind] = ''; await this.apply(kind, ''); continue; }
      if (this.list.hidden) {                       // Chrome hides ids/names until the mic is allowed once
        if (kind === 'input') await this.apply(kind, w.id);   // getUserMedia still takes the saved id (falls back if stale)
        continue;                                   // speakers wait for afterGrant()
      }
      const m = matchDevice(kind === 'input' ? this.list.inputs : this.list.outputs, w.id, w.label);
      if (m.how === 'missing') {
        await this.apply(kind, '');
        if (this.missingNow[kind] !== (w.label || w.id)) { this.missingNow[kind] = w.label || w.id; this.notifyMissing(kind, w.label || 'the saved device'); }
        continue;
      }
      if (this.missingNow[kind] && why === 'change') toasts.show('ok', kind === 'input' ? 'Microphone back' : 'Speakers back', `${m.label} is connected again — ORA is using it.`);
      this.missingNow[kind] = '';
      if (m.how === 'label') { this.save(kind, m.id, m.label); engine.log('info', `audio: ${kind} re-matched by name "${m.label}" (Windows changed its id)`); }
      await this.apply(kind, m.id);
    }
    if (!this.list.hidden) this.resolvedVisible = true;
    if (why === 'boot' || why === 'grant') engine.log('info', `audio: input ${this.describe('input')} · output ${this.describe('output')}${why === 'grant' ? ' (after mic allowed)' : ''}`);
    this.render();
  },
  describe(kind) {
    const w = this.want(kind), active = kind === 'input' ? engine.inputId : engine.outputId;
    if (!w.id && !w.label) return 'Windows default';
    if (this.missingNow[kind]) return `"${w.label}" missing → Windows default`;
    return `"${w.label || w.id.slice(0, 12)}"${active === w.id ? '' : ' (pending mic permission)'}`;
  },
  async apply(kind, id) {
    if (kind === 'input') { if (engine.inputId !== id) await engine.setInput(id); }
    else if (engine.outputId !== id) await engine.setOutput(id);
  },
  async afterGrant() {                              // first Listen: names appear, speakers can be applied
    if (this.resolvedVisible) return;
    await this.run(async () => { await this.refresh(); await this.resolve('grant'); });
  },
  async fallback(m) {
    await this.refresh();
    const w = this.want(m.kind);
    const hit = !this.list.hidden && matchDevice(m.kind === 'input' ? this.list.inputs : this.list.outputs, m.lost ? '' : w.id === m.id ? '' : w.id, w.label);
    if (hit && hit.how === 'label' && hit.id && hit.id !== m.id) {        // same device under a new id
      this.save(m.kind, hit.id, hit.label); engine.log('info', `audio: ${m.kind} re-matched by name "${hit.label}" after ${m.error}`);
      await this.apply(m.kind, hit.id); this.render(); return;
    }
    if (m.kind === 'input' && m.lost) await engine.setInput('');
    const name = w.label || this.nameOf(m.kind, m.id) || 'The chosen device';
    if (this.missingNow[m.kind] !== (w.label || m.id)) { this.missingNow[m.kind] = w.label || m.id; this.notifyMissing(m.kind, name, m.error); }
    this.render();
  },
  notifyMissing(kind, name, err) {
    const mic = kind === 'input';
    toasts.show('warn', mic ? 'Microphone not found' : 'Speakers not found',
      `“${name}” isn’t available${err === 'NotReadableError' ? ' (another app has it)' : ''}. ORA is using the Windows default ${mic ? 'mic' : 'speakers'} — plug it back in or pick another in Tune › Audio.`,
      { actions: [{ label: 'Open Tune › Audio', cls: 'ghost', keep: true, run: () => this.reveal() }] });
    engine.log('error', `audio: ${kind} "${name}" not available${err ? ` (${err})` : ''} → Windows default`);
  },
  save(kind, id, label) {
    const v = { [`audio_${kind}_id`]: id, [`audio_${kind}_label`]: label };
    Object.assign(app.values, v);
    engine.applySettings(v);
  },
  async pick(kind, id) {
    const label = this.nameOf(kind, id);
    this.save(kind, id, label);
    this.missingNow[kind] = '';
    await this.run(async () => {
      if (kind === 'input') {
        const r = await engine.setInput(id); engine.log('info', `audio: input → ${label ? `"${label}"` : 'Windows default'}${r && r.live ? ' (live)' : ''}`);
      }
      else { const r = await engine.setOutput(id); engine.log('info', `audio: output → ${label ? `"${label}"` : 'Windows default'} (${r.mode}${r.ok ? '' : ', failed: ' + r.error})`); }
    });
    this.render();
  },
  reset() { this.pick('input', ''); this.pick('output', ''); },
  remote(applied) {                                 // another tab changed the choice
    if ('camera_id' in applied || 'vision_enabled' in applied) this.renderCam();
    if (!['audio_input_id', 'audio_output_id'].some((k) => k in applied)) return;
    this.run(() => this.resolve('remote'));
  },
  async startCheck() {
    try {
      const r = await engine.previewStart(engine.inputId);
      this.checking = true;
      clearTimeout(this.checkTimer); this.checkTimer = setTimeout(() => this.stopCheck(), 15000);
      if (this.list.hidden) await this.afterGrant();
      const sub = $('au-lvl-sub'); if (sub) sub.textContent = `Checking ${r.label || 'the mic'} for 15 s — talk normally.`;
    } catch (e) {
      const denied = /denied|NotAllowed|Permission/i.test(String(e && (e.name + ' ' + e.message)));
      toasts.show('err', denied ? 'Microphone blocked' : 'Microphone unavailable', denied ? 'Chrome is blocking the microphone for this page. Click the mic icon in the address bar and allow it.' : 'That mic didn’t answer. Pick another or check it in Windows sound settings.', { detail: String(e && (e.name + ': ' + e.message)) });
    }
    this.render(); this.meterLoop();
  },
  async stopCheck() {
    clearTimeout(this.checkTimer);
    if (!this.checking) return;
    this.checking = false; await engine.previewStop(true);
    this.render();
  },
  async tone() {
    try {
      const r = await engine.testTone();
      const name = this.nameOf('output', r.sink) || this.defName('output');
      const sub = $('au-out-sub'); if (sub) sub.textContent = `Tone sent to ${name}.`;
      engine.log('info', `audio: test tone → ${r.sink ? `"${name}"` : name} (${r.rate} Hz)`);
      setTimeout(() => this.render(), 2500);
    } catch (e) { toasts.show('err', 'Test tone failed', String(e && e.message || e)); }
  },
  meterLoop() {
    if (this.lvlTimer) return;
    this.lvlTimer = setInterval(() => {
      const v = engine.inputLevel ? engine.inputLevel() : null;
      if (v == null) { clearInterval(this.lvlTimer); this.lvlTimer = 0; this.lvlPct = -1; return; }
      // A4 O5: Tune closed / column hidden / tab in the background → no DOM work at all (was a forced
      // style + layout 20×/s via offsetParent, all session long while listening)
      if (dock.tab !== 'tune' || (dock.off && dock.off[dock.view] && dock.off[dock.view].right) || document.hidden) {
        if (this.lvlPct > 0) { const el = $('au-mtr'); if (el) { el.style.setProperty('--v', '0%'); el.classList.remove('hot'); } this.lvlPct = 0; }
        return;
      }
      const el = $('au-mtr'); if (!el) return;
      // …or the row is scrolled out of the Tune pane (the element is rebuilt on render — re-observe it)
      if (el !== this.ioEl && typeof IntersectionObserver === 'function') {
        if (this.io) this.io.disconnect();
        this.ioEl = el; this.ioSeen = true;
        this.io = new IntersectionObserver((es) => { this.ioSeen = es[es.length - 1].isIntersecting; });
        this.io.observe(el);
      }
      if (this.ioSeen === false) return;
      const pct = Math.round(v * 100); if (pct === this.lvlPct) return;
      this.lvlPct = pct; el.style.setProperty('--v', pct + '%'); el.classList.toggle('hot', pct > 12); el.setAttribute('aria-valuenow', String(pct));
    }, 50);
  },
  reveal(row = 'au-in') {
    dock.switch('tune');
    setTimeout(() => { const r = $(row); if (r) { r.scrollIntoView({ block: 'center', behavior: 'smooth' }); r.classList.add('flash'); setTimeout(() => r.classList.remove('flash'), 1400); } }, 60);
  },
  render() {
    const L = this.list, si = $('au-in-sel'), so = $('au-out-sel'); if (!si || !so) return;
    const fill = (sel, kind, devs) => {
      const w = this.want(kind), active = kind === 'input' ? engine.inputId : engine.outputId;
      const opts = [`<option value="">${esc(this.defName(kind))}</option>`]
        .concat(devs.map((d) => `<option value="${esc(d.id)}">${esc(d.label || 'Unnamed device')}</option>`));
      if (L.hidden) opts.push(`<option value="" disabled>Press Listen once to see your devices</option>`);
      if (w.id && !devs.some((d) => d.id === w.id) && !this.missingNow[kind] && L.hidden) opts.push(`<option value="${esc(w.id)}">${esc(w.label || 'Saved device')}</option>`);
      sel.innerHTML = opts.join('');
      const want = devs.some((d) => d.id === active) ? active : (L.hidden && w.id ? w.id : '');
      sel.value = want; if (sel.value !== want) sel.value = '';
    };
    fill(si, 'input', L.inputs); fill(so, 'output', L.outputs);
    const wi = this.want('input'), wo = this.want('output');
    $('au-in-sub').textContent = this.missingNow.input ? `“${wi.label || 'Saved mic'}” not connected — using the Windows default.`
      : engine.micOn ? `Live · ${engine.micLabel || 'listening'}`
      : L.hidden ? 'Chrome shows device names after the mic is allowed once.' : 'Used when you press Listen. Switching while listening is instant.';
    $('au-in-sub').classList.toggle('bad', !!this.missingNow.input);
    const noSink = L.sink === 'none';
    so.disabled = noSink;
    $('au-out-sub').textContent = noSink ? 'This browser can’t choose speakers — ORA plays through the Windows default. Use Chrome or Edge.'
      : this.missingNow.output ? `“${wo.label || 'Saved speakers'}” not connected — using the Windows default.`
      : L.hidden && wo.id ? `${wo.label || 'Saved speakers'} — applied after the mic is allowed.`
      : `ORA’s voice plays through ${this.nameOf('output', engine.outputId) || this.defName('output')}.`;
    $('au-out-sub').classList.toggle('bad', !!this.missingNow.output);
    const chk = $('au-check'), lsub = $('au-lvl-sub');
    chk.hidden = engine.micOn; chk.textContent = this.checking ? 'Stop' : 'Check'; chk.setAttribute('aria-pressed', String(this.checking));
    if (engine.micOn) lsub.textContent = 'Live — this is what ORA hears.';
    else if (!this.checking) lsub.textContent = 'Press Check and talk — the bar should move.';
    if (engine.micOn || this.checking) this.meterLoop();
  },
};
