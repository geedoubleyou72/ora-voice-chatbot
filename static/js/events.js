import { $, DEMO, dateLabel } from '/static/js/util.js';
import { advisorPane } from '/static/js/panes/advisor.js';
import { app } from '/static/js/bus.js';
import { applyAppearance, stage, stageUI } from '/static/js/stage.js';
import { audioDev } from '/static/js/panes/audio.js';
import { banners, toasts, translateNotice } from '/static/js/notify.js';
import { claudeKey } from '/static/js/panes/claude.js';
import { dock } from '/static/js/layout.js';
import { engine, inputMeter } from '/static/js/core.js';
import { firstRunCheck, imageCards, transcript, workMode } from '/static/js/transcript.js';
import { interviewUI, memoryPane } from '/static/js/panes/memory.js';
import { leakWatch, systemPane } from '/static/js/panes/system.js';
import { meters, rail, transport } from '/static/js/transport.js';
import { tune } from '/static/js/panes/tune.js';
import { turnClock } from '/static/js/clock.js';
import { voiceprint } from '/static/js/panes/voiceprint.js';
// ============================================================================
// ENGINE EVENTS
// ============================================================================
engine.on('connected', () => { app.connected = true; $('conn').className = 'conn'; banners.hide('net'); composerEnabled(true); rail.refresh(); });
engine.on('disconnected', () => {
  app.connected = false; $('conn').className = 'conn off';
  banners.show('net', 'info', 'Connection lost — reconnecting…', 'ORA’s server stopped answering. It will reconnect on its own; if it doesn’t, relaunch ORA.', [], 'wifi-off');
  // O4 #2: the mic is still open in the engine and is re-announced on reconnect — keep the button
  // truthful, or the first Listen click after a restart turns the mic OFF. O4 #16: end the live clock.
  composerEnabled(false); transport.setMicUi(engine.micOn); turnClock.cancel(); rail.stopLive(); rail.refresh();
});
engine.on('hello', (m) => {
  // ORA was updated + restarted while this tab stayed open: load the new interface
  if (!DEMO && m.build) { if (app.build && app.build !== m.build) { location.reload(); return; } app.build = m.build; }
  if (!DEMO) setTimeout(() => engine.uiReport(m.build), 800);
  app.hello = m; app.schema = m.settings; app.values = { ...m.settings.values }; app.voices = m.voices || [];
  if (!Object.keys(app.base).length) { app.base = { ...m.settings.values }; app.baseKind = 'launch'; }
  applyAppearance(app.values);
  app.state = m.state; rail.refresh();
  tune.build(); tune.sync(app.values, true); voiceprint.render(m.speaker);
  audioDev.init();
  stageUI.init(m.appearance);
  if (m.health) { app.health = m.health; systemPane.render(m.health); banners.fromHealth(m.health); tune.voice(m.health.tts); }
  transcript.restore(m.history || []);
  if (m.image) imageCards.progress(m.image);
  if (dock.tab === 'memory') memoryPane.open();
  app.memory = m.memory || null; memoryPane.counts(m.memory);
  interviewUI.update(m.interview);
  firstRunCheck(m);
  workMode.update(m.work && (m.work.on || m.work.busy) ? { on: !!m.work.on, phase: m.work.busy ? 'switching' : 'on', model: m.work.model, quiet: true } : { on: false, phase: 'off', quiet: true });
  topbar(); transport.lookUi();
});
engine.on('state', (m) => {
  const prev = app.state; app.state = m.state;
  if (stageUI.vis.turn != null && ['idle', 'listening', 'sleeping'].includes(m.state)) stageUI.visEnd(5000);   // A12: thumbnail fades 5 s after the reply
  if (stage) { stage.setState(m.state); stageUI.word(m.state); }
  if (m.state === 'thinking') turnClock.begin(m.turn);
  if (m.state === 'speaking') rail.setSub('Esc or talk to stop');
  if (['idle', 'listening', 'sleeping', 'painting'].includes(m.state) && ['thinking', 'speaking'].includes(prev)) turnClock.end();
  if (m.state === 'sleeping') transcript.sys('info', 'Sleeping', `Say “${app.values.wake_phrase || 'the wake phrase'}” to wake me.`, 'moon');
  rail.refresh();
});
engine.on('stt', (m) => {
  turnClock.stt(m);
  if (m.text && m.text.trim()) transcript.user('voice', m.text);
  if (m.claimed) voiceprint.claimed();   // A13 S3: "that was me" said out loud
});
engine.on('token', (m) => { turnClock.token(m); transcript.token(m); imageCards.tryAttach(m.turn); });
engine.on('reply', (m) => { transcript.reply(m); imageCards.tryAttach(m.turn); });
engine.on('work_mode', (m) => { workMode.update(m); transport.lookUi(); });
engine.on('work_think', (m) => transcript.thinking(m));
engine.on('cancel', (m) => { transcript.cancel(m); turnClock.cancel(m); engine.lookCancel(m); if (stageUI.vis.turn === m.turn) stageUI.visEnd(0); });
// A12 vision: the server asks this tab for ONE camera frame; the camera is closed the moment it's taken
engine.on('look', (m) => engine.look(m, audioDev.cameraId()));
engine.on('look_cancel', (m) => engine.lookCancel(m));
engine.on('vision', (m) => stageUI.vision(m));
engine.on('camera', (m) => transport.lookBusy(m));
engine.on('camera_prompt', () => toasts.show('info', 'Allow the camera', 'Chrome is asking whether ORA may use the camera — click Allow in the address bar. It’s only on while ORA looks.'));
engine.on('camera_fallback', (m) => toasts.show('warn', 'Camera not found', `The camera you picked isn’t connected — ORA used ${m.label || 'the Windows default camera'}. Pick another in Tune › Audio.`));
engine.on('audio_start', () => {});
engine.on('audio_end', () => { meters.out(0); });
engine.on('metrics', (m) => { stageUI.metrics(m); turnClock.metrics(m); transcript.metrics(m); systemPane.spark(m); topbar(); });
engine.on('meter', (m) => { meters.vad(m.vad); if (inputMeter) inputMeter.setVad(m.vad); });
engine.on('mic_level', (m) => meters.mic(m.peak));
engine.on('mic', (m) => { if (inputMeter) inputMeter.setMic(m.on); transport.setMicUi(m.on); if (!m.on) { meters.mic(0); meters.vad(0); } rail.refresh(); });
engine.on('playback', (m) => {
  if (m.type === 'level') meters.out(m.rms);
  else if (m.type === 'started') turnClock.firstAudio(m);
  else if (m.type === 'ended' || m.type === 'flushed') meters.out(0);
  else if (m.type === 'underrun') underrun(m);
});
engine.on('speaker_status', (m) => voiceprint.render(m));
engine.on('claude_status', (m) => claudeKey.render(m));
engine.on('claude', (m) => claudeKey.turn(m));
engine.on('enroll', (m) => voiceprint.enrollMsg(m));
engine.on('voice_ignored', (m) => voiceprint.ignoredList(m.items || []));
engine.on('voiceprint_stats', (m) => voiceprint.stats(m));
engine.on('voice_clip', (m) => voiceprint.clip(m));
engine.on('speaker', (m) => {
  voiceprint.last = m;
  if (!m.ok) { rail.setSub(`${m.barge ? 'kept talking' : 'ignored'} — not your voice (${m.score.toFixed(2)} < ${m.bar.toFixed(2)})`); voiceprint.ignored++; voiceprint.render(); voiceprint.missed(m); }
});
engine.on('notice', (m) => {
  const t = translateNotice(m);
  toasts.show(t.level, t.title, t.body, { actions: t.actions, detail: t.detail });
  if (t.level === 'err' || (t.level === 'warn' && /crash|restart/i.test(m.text))) transcript.sys(t.level, t.title, t.body, t.level === 'err' ? 'circle-alert' : 'alert');
});
engine.on('health', (m) => { app.health = m; transport.lookUi(); if (m.claude) claudeKey.render(m.claude, true); systemPane.render(m); tune.voice(m.tts); tune.brainModels(m.llm); banners.fromHealth(m); rail.refresh(); leakWatch.render(m.watchdog); });
engine.on('settings', (m) => { tune.echo(m); transport.lookUi(); });
engine.on('appearance', (m) => stageUI.remote(m.data));
engine.on('memory', (m) => memoryPane.saved(m));
engine.on('memory_data', (m) => memoryPane.render(m));
engine.on('mem', (m) => memoryPane.on(m));
engine.on('forgot', (m) => transcript.forgot(m));
engine.on('interview', (m) => interviewUI.update(m));
engine.on('memory_chat', (m) => transcript.pastChat(m));
engine.on('advisor', (m) => {
  if (m.values && app.schema) { app.values = { ...app.values, ...m.values }; tune.sync(m.values, false); applyAppearance(app.values); }
  tune.chips(m); tune.userPresets(m.presets || {});
  advisorPane.render(m);
});
engine.on('image_progress', (m) => imageCards.progress(m));
engine.on('image_done', (m) => imageCards.done(m));
engine.on('image_failed', (m) => imageCards.failed(m));
engine.on('image_source', (m) => imageCards.source(m));
engine.on('image_queued', (m) => imageCards.queued(m));
engine.on('image_attach', (m) => imageCards.attach(m));
engine.on('recall', (m) => { stageUI.recall(m); rail.setSub(`recalled ${m.hits} from memory · ${m.ms} ms${m.callback ? ' · callback' : ''}`); });
engine.on('reset_done', () => { transcript.clear(); transcript.divider(`New conversation · ${dateLabel()}`); app.turnCount = 0; rail.setSub('new conversation · memory summary kept'); topbar(); });

export let lastUnderrun = -1e9;
export function underrun(m) {
  const now = performance.now(); if (now - lastUnderrun < 5000) return; lastUnderrun = now;
  toasts.show('warn', 'Audio hiccup', `Playback ran dry (${m.count}×). The buffer is now ${m.prebufferMs} ms; raise Prebuffer in Tune › Flow if it keeps happening.`);
}

export function composerEnabled(on) { $('composer').disabled = !on; $('send').disabled = !on; $('listen').disabled = !on; $('stop').disabled = !on; $('new').disabled = !on; $('look-cam').disabled = !on; $('look-scr').disabled = !on; workMode.button(); transport.lookUi(); }
export function topbar() {
  $('ttl').textContent = 'Today';
  const bits = [dateLabel(), `${app.turnCount} turn${app.turnCount === 1 ? '' : 's'}`];
  if (app.history.length) bits.push('continued from last session');
  if (workMode.on) bits.push(workMode.switching ? 'switching models…' : 'work mode');
  $('tsub').textContent = bits.join(' · ');
  $('tx-meta').textContent = `${app.turnCount} turn${app.turnCount === 1 ? '' : 's'}`;
}
