import { $, clamp, esc, icon, qs, qsa, store } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { applyAppearance, stageUI } from '/static/js/stage.js';
import { audioDev } from '/static/js/panes/audio.js';
import { claudeKey } from '/static/js/panes/claude.js';
import { confirmDialog, toasts } from '/static/js/notify.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { meters, rail } from '/static/js/transport.js';
import { voiceprint } from '/static/js/panes/voiceprint.js';
import { stateBlock, wire } from '/static/js/states.js';
// ============================================================================
// TUNE — every SCHEMA field rendered by type; live apply; echo-sync; resets; presets
// ============================================================================
export const HELP = {   // UI copy for fields whose schema has no help; units and ranges in words
  voice_wav: 'wav / mp3 / flac / ogg under voices/ · conditioned on change', tts_temperature: '0.1 flat · 1.5 wild', tts_device: 'Restarts the voice worker',
  max_tokens: 'tokens · 32 to 600', llm_temperature: '0 literal · 1.5 loose', system_prompt: 'System prompt. Memory layers are appended after this.',
  first_chunk_chars: 'min chars before the first cut · 4 to 80', later_chunk_chars: 'min chars · 20 to 200', prebuffer_ms: 'ms of audio before playback starts · 0 to 1500',
  vad_threshold: 'VAD threshold · 0.2 to 0.9 · the tick on the VAD meter', silence_ms: 'ms · 150 to 1500', barge_in: 'Barge-in stops ORA within 150 ms',
  stt_device: 'Reloads Whisper', stt_compute: 'Reloads Whisper', whisper_model: 'Takes effect on next launch',
  wake_phrase: 'Wakes ORA from sleep', wake_reply: 'Spoken on wake', hibernate_minutes: 'minutes idle · 0 = never', greeting: 'Spoken when you start listening', greeting_pause_ms: 'ms · 0 to 3000 · quiet beat before the greeting',
  history_turns: 'recent exchanges the model sees · 1 to 40', memory_enabled: 'Profile, episodes and archive across sessions', episodes_enabled: 'idle-time summaries · stops when you talk', profile_learn: 'adds stated facts to profile.md',
  memory_seed_turns: 'turns from last session · 0 to 10', memory_prompt_chars: 'only while Recall is off or loading · 0 to 6000',
  recall_enabled: 'searches past talks before each answer', proactive_callbacks: 'open threads at start · callbacks at most every 5 turns',
  llm_base_url: 'Rebuilds the client', llm_timeout_s: 'seconds · 10 to 300', log_level: 'Applies live · logs/app.log', turn_watchdog_s: 'seconds before a stuck turn is cancelled · 15 to 300',
  reduced_motion: 'Removes crawl, blink and spring motion',
};
// A18: choice values shown under a nicer name; brain model inputs share one suggestion list (the active backend's models)
export const CHOICE_LABELS = { ollama: 'Ollama', lmstudio: 'LM Studio' };
const MODEL_KEYS = ['ollama_model', 'llm_model', 'work_model', 'ollama_work_model'];
export const LABELS = { max_tokens: 'Reply length', hibernate_minutes: 'Sleep after', history_turns: 'Conversation memory', memory_seed_turns: 'Carry over', memory_prompt_chars: 'Profile extras', llm_timeout_s: 'LLM timeout', turn_watchdog_s: 'Turn watchdog', first_chunk_chars: 'First clause', later_chunk_chars: 'Later clauses', prebuffer_ms: 'Prebuffer' };

// keys the advisor manages; each Tune row carries an "auto" / "yours" chip
export const AUTO_KEYS = ['max_tokens', 'first_chunk_chars', 'later_chunk_chars', 'prebuffer_ms', 'history_turns', 'memory_prompt_chars', 'silence_ms', 'stt_device', 'stt_compute'];
export const PRESET_KEYS = ['first_chunk_chars', 'later_chunk_chars', 'prebuffer_ms', 'max_tokens', 'silence_ms'];

export const tune = {
  rows: {}, timers: {}, sent: {}, lastPreset: store.get('ora.preset', null), awaitingDefaults: false, built: false, overrides: [], presets: {},
  field(key) { return app.schema.fields.find((f) => f.key === key); },
  build() {
    if (this.built) return; this.built = true;
    const root = $('tune-sections'); root.innerHTML = '';
    // presets — built-ins in the segmented control, user presets + save below
    const pr = $('presets'); pr.innerHTML = '';
    for (const p of app.schema.presets || []) { const b = document.createElement('button'); b.dataset.p = p; b.textContent = p[0].toUpperCase() + p.slice(1); b.setAttribute('aria-pressed', 'false'); b.onclick = () => this.applyPreset(p, b.textContent); pr.appendChild(b); }
    this.userPresets(this.presets);
    for (const [sec, label] of app.schema.sections) {
      const fields = app.schema.fields.filter((f) => f.section === sec);
      if (!fields.length) continue;
      const wrap = document.createElement('div'); wrap.className = 'sect'; wrap.dataset.section = sec;
      const isAdv = sec === 'advanced';
      if (isAdv) {
        wrap.innerHTML = `<button class="adv-toggle" id="advt" aria-expanded="false" aria-controls="adv">${icon('chevron-right')}Advanced</button><div class="adv group" id="adv"></div>`;
        qs('#advt', wrap).onclick = () => { const open = !qs('#adv', wrap).classList.contains('open'); qs('#adv', wrap).classList.toggle('open', open); qs('#advt', wrap).setAttribute('aria-expanded', String(open)); };
      } else {
        wrap.innerHTML = `<div class="sect-h"><span class="caps">${esc(label)}</span><button class="lnk" data-reset-section="${sec}">Reset section</button></div><div class="group"></div>`;
        qs('[data-reset-section]', wrap).onclick = () => this.resetSection(sec);
      }
      const group = qs('.group', wrap);
      if (sec === 'ears') group.appendChild(voiceprint.row());
      if (sec === 'appearance') group.appendChild(stageUI.row());
      if (sec === 'brain') group.appendChild(claudeKey.row());
      if (sec === 'audio') { for (const r of audioDev.rows()) group.appendChild(r); qs('[data-reset-section]', wrap).onclick = () => audioDev.reset(); }
      for (const f of fields) if (f.type !== 'device') group.appendChild(this.row(f));
      if (isAdv) {
        const r = document.createElement('div'); r.className = 'row';
        r.innerHTML = `<div class="lab"><b>Reset everything</b><small>Every setting back to its default. Memory is untouched.</small></div><div class="ctl span2"><button class="btn sm danger" id="reset-all">Reset all…</button></div><span></span>`;
        qs('#reset-all', r).onclick = async () => { if (await confirmDialog('Reset every setting?', `All ${app.schema.fields.length} settings go back to their defaults. Memory, voices and logs are untouched.`, 'Reset all')) { this.awaitingDefaults = true; engine.resetSettings(); } };
        group.appendChild(r);
        const note = document.createElement('div'); note.className = 'danger-note'; note.textContent = 'Settings persist to settings.json in the app folder. A corrupt file falls back to defaults and logs a warning.'; group.appendChild(note);
        const sh = document.createElement('div'); sh.className = 'sect-h'; sh.style.marginTop = '8px'; sh.innerHTML = `<span></span><button class="lnk" data-reset-section="advanced">Reset section</button>`; qs('button', sh).onclick = () => this.resetSection('advanced'); wrap.appendChild(sh);
      }
      root.appendChild(wrap);
    }
    $('filter').addEventListener('input', () => this.filter());
    document.addEventListener('click', (e) => { if (!e.target.closest('.pop') && !e.target.closest('.voicebtn')) this.closePop(); });
    for (const key of AUTO_KEYS) this.paintChip(key);
    this.sub();
  },
  labelOf(f) { return LABELS[f.key] || f.label.replace(/\s*\(.*\)$/, ''); },
  helpOf(f) { return f.help || HELP[f.key] || (f.min != null ? `${f.min} to ${f.max}` : ''); },
  row(f) {
    const r = document.createElement('div'); r.className = 'row'; r.dataset.key = f.key;
    if (f.backend) r.dataset.backend = f.backend;     // A18: shown only while that backend runs the brain
    const tag = f.restart ? `<span class="tag warn">restart</span>` : '';
    const chip = AUTO_KEYS.includes(f.key) ? `<button class="chip auto" data-chip="${esc(f.key)}" title="Managed by the advisor — change it by hand and it becomes yours" aria-label="${esc(this.labelOf(f))}: managed by the advisor">auto</button>` : '';
    const lab = `<div class="lab"><b>${esc(this.labelOf(f))}${tag}${chip}</b><small>${esc(this.helpOf(f))}</small></div>`;
    const reset = `<button class="reset" title="Reset" aria-label="Reset ${esc(this.labelOf(f))}">${icon('reset')}</button>`;
    let ctl = '';
    if (f.type === 'int' || f.type === 'float') {
      ctl = `<div class="ctl"><input type="range" min="${f.min}" max="${f.max}" step="${f.step || 1}" aria-label="${esc(this.labelOf(f))}"></div><input class="val" inputmode="decimal" aria-label="${esc(this.labelOf(f))} value">${reset}`;
    } else if (f.type === 'bool') {
      ctl = `<div class="ctl span2"><button class="sw" role="switch" aria-checked="false" aria-label="${esc(this.labelOf(f))}"></button></div>${reset}`;
    } else if (f.type === 'choice' && (f.key === 'theme' || f.key === 'tts_engine' || f.key === 'llm_backend')) {
      r.classList.add('wide');
      ctl = `${reset}<div class="ctl"><div class="seg-ctl sm" role="group" aria-label="${esc(this.labelOf(f))}">${f.choices.map((c) => `<button data-v="${esc(c)}" aria-pressed="false">${esc(CHOICE_LABELS[c] || c[0].toUpperCase() + c.slice(1))}</button>`).join('')}</div></div>`;
    } else if (f.type === 'choice') {
      ctl = `<div class="ctl span2"><select class="sel" aria-label="${esc(this.labelOf(f))}">${f.choices.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select></div>${reset}`;
    } else if (f.type === 'voice') {
      ctl = `<div class="ctl span2"><button class="voicebtn" aria-haspopup="listbox" aria-expanded="false"><i></i><span></span>${icon('chevron-right')}</button></div>${reset}<div class="pop" role="listbox" aria-label="Voices"></div>`;
    } else if (f.type === 'text') {
      r.classList.add('wide');
      ctl = `${reset}<div class="ctl"><textarea class="txt" rows="4" aria-label="${esc(this.labelOf(f))}"></textarea></div>`;
    } else {
      const dl = MODEL_KEYS.includes(f.key) ? ' list="dl-brain-models" autocomplete="off"' : '';
      ctl = `<div class="ctl span2"><input class="inp" type="text" spellcheck="false"${dl} aria-label="${esc(this.labelOf(f))}"></div>${reset}`;
    }
    r.innerHTML = lab + ctl;
    this.rows[f.key] = r;
    this.wire(f, r);
    return r;
  },
  // ---- advisor chips: "auto" (managed) or "yours" (in overrides; click hands it back)
  chips(m) {
    this.overrides = Array.isArray(m.overrides) ? m.overrides : [];
    for (const key of AUTO_KEYS) this.paintChip(key);
  },
  paintChip(key) {
    const r = this.rows[key]; if (!r) return; const c = qs('[data-chip]', r); if (!c) return;
    const yours = this.overrides.includes(key), label = this.labelOf(this.field(key));
    c.className = 'chip ' + (yours ? 'yours' : 'auto');
    c.innerHTML = yours ? `${icon('lock')}yours` : 'auto';
    c.title = yours ? 'Set by you — click to hand it back to the advisor' : 'Managed by the advisor — change it by hand and it becomes yours';
    c.setAttribute('aria-label', `${label}: ${yours ? 'set by you — hand back to the advisor' : 'managed by the advisor'}`);
    c.onclick = yours ? () => { engine.advisorRelease([key]); c.className = 'chip auto'; c.textContent = 'auto'; } : null;
  },
  // ---- user presets row: chips with X, plus "Save current as preset…"
  userPresets(presets) {
    this.presets = presets || {};
    const root = $('presets-user'); if (!root) return;
    root.innerHTML = '';
    for (const name of Object.keys(this.presets)) {
      const w = document.createElement('span'); w.className = 'pbtn'; w.dataset.p = name; w.setAttribute('aria-pressed', 'false');
      w.innerHTML = `<button class="name" title="Apply preset">${esc(name)}</button><button class="del" aria-label="Delete preset ${esc(name)}" title="Delete">${icon('x')}</button>`;
      qs('.name', w).onclick = () => this.applyPreset(name, name);
      qs('.del', w).onclick = async () => { if (await confirmDialog('Delete this preset?', `“${name}” is removed from settings.json. The values it set stay as they are.`)) engine.presetDelete(name); };
      root.appendChild(w);
    }
    const save = document.createElement('button'); save.className = 'btn sm ghost'; save.innerHTML = `${icon('save')}Save current as preset…`;
    save.onclick = () => {
      const f = document.createElement('span'); f.className = 'savef';
      f.innerHTML = `<input class="inp" type="text" maxlength="32" placeholder="Preset name · Enter saves" aria-label="New preset name"><button class="btn sm ghost" type="button">Cancel</button>`;
      const inp = qs('input', f);
      const close = () => { f.replaceWith(save); save.focus(); };
      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { const n = inp.value.trim().replace(/\s+/g, ' '); if (!n) return; if ((app.schema.presets || []).includes(n.toLowerCase())) { inp.setCustomValidity('x'); inp.title = 'That name is a built-in preset'; toasts.show('warn', 'Pick another name', `“${n}” is a built-in preset.`); return; } engine.presetSave(n); toasts.show('ok', 'Preset saved', `${n} — ${PRESET_KEYS.map((k) => this.labelOf(this.field(k)).toLowerCase()).join(', ')}`); close(); }
        if (e.key === 'Escape') { e.stopPropagation(); close(); }
      });
      qs('button', f).onclick = close;
      save.replaceWith(f); inp.focus();
    };
    root.appendChild(save);
    this.presetState();
  },
  applyPreset(name, label) { this.lastPreset = name; store.set('ora.preset', name); engine.presetApply(name); toasts.show('ok', 'Preset applied', `${label} — first clause, later clauses, prebuffer, reply length, silence`); },
  wire(f, r) {
    const resetBtn = qs('.reset', r); resetBtn.onclick = () => this.set(f.key, app.base[f.key], true);
    const slow = f.type === 'str' || f.type === 'text';
    if (f.type === 'int' || f.type === 'float') {
      const rng = qs('input[type=range]', r), val = qs('.val', r);
      rng.addEventListener('input', () => { this.paint(f, r, +rng.value); this.queue(f.key, this.num(f, rng.value), 150); });
      const commit = () => { const v = this.num(f, val.value); if (Number.isNaN(v)) { this.paint(f, r, app.values[f.key]); return; } const c = clamp(v, f.min, f.max); this.paint(f, r, c); this.queue(f.key, c, 0); };
      val.addEventListener('change', commit); val.addEventListener('keydown', (e) => { if (e.key === 'Enter') { commit(); val.blur(); } });
    } else if (f.type === 'bool') {
      const sw = qs('.sw', r); sw.onclick = () => { const v = sw.getAttribute('aria-checked') !== 'true'; this.paint(f, r, v); this.queue(f.key, v, 0); };
    } else if (f.type === 'choice' && qs('.seg-ctl', r)) {
      qsa('.seg-ctl button', r).forEach((b) => b.onclick = () => { this.paint(f, r, b.dataset.v); this.queue(f.key, b.dataset.v, 0); });
    } else if (f.type === 'choice') {
      const sel = qs('select', r); sel.onchange = () => { this.paint(f, r, sel.value); this.queue(f.key, sel.value, 0); };
    } else if (f.type === 'voice') {
      const btn = qs('.voicebtn', r), pop = qs('.pop', r);
      btn.onclick = (e) => { e.stopPropagation(); const open = !pop.classList.contains('on'); this.closePop(); if (open) { this.voiceList(f, r); pop.classList.add('on'); btn.setAttribute('aria-expanded', 'true'); const cur = qs('.vitem[aria-selected="true"]', pop); (cur || qs('.vitem', pop)).focus(); } };
      pop.addEventListener('keydown', (e) => { const items = qsa('.vitem', pop); const i = items.indexOf(document.activeElement); if (e.key === 'ArrowDown') { e.preventDefault(); (items[i + 1] || items[0]).focus(); } if (e.key === 'ArrowUp') { e.preventDefault(); (items[i - 1] || items[items.length - 1]).focus(); } });
    } else if (f.type === 'text') {
      const ta = qs('textarea', r); ta.addEventListener('input', () => { this.mark(f, r, ta.value); this.queue(f.key, ta.value, 600); });
    } else {
      const inp = qs('.inp', r); inp.addEventListener('input', () => { this.mark(f, r, inp.value); this.queue(f.key, inp.value, 600); });
      inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') { this.queue(f.key, inp.value, 0); inp.blur(); } });
    }
    void slow;
  },
  num(f, v) { return f.type === 'int' ? Math.round(parseFloat(v)) : parseFloat(v); },
  fmt(f, v) { if (f.type === 'float') { const d = (String(f.step || 0.01).split('.')[1] || '').length; return (+v).toFixed(Math.max(1, Math.min(2, d))); } return String(v); },
  paint(f, r, v) {
    // paints the control for value v (no send) and updates the dirty state
    if (f.type === 'int' || f.type === 'float') { const rng = qs('input[type=range]', r), val = qs('.val', r); rng.value = v; const p = (v - f.min) / (f.max - f.min) * 100; rng.style.setProperty('--p', clamp(p, 0, 100) + '%'); if (document.activeElement !== val) val.value = this.fmt(f, v); if (f.key === 'vad_threshold') meters.tick(v); }
    else if (f.type === 'bool') { qs('.sw', r).setAttribute('aria-checked', String(!!v)); }
    else if (f.type === 'choice' && qs('.seg-ctl', r)) { qsa('.seg-ctl button', r).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v))); }
    else if (f.type === 'choice') { qs('select', r).value = v; }
    else if (f.type === 'voice') { const vv = app.voices.find((x) => x.path === v); qs('.voicebtn span', r).textContent = vv ? vv.name : (v ? String(v).split(/[\\/]/).pop() : 'Built-in'); this.voiceDot(r); }
    else if (f.type === 'text') { const ta = qs('textarea', r); if (document.activeElement !== ta) ta.value = v ?? ''; }
    else { const inp = qs('.inp', r); if (document.activeElement !== inp) inp.value = v ?? ''; }
    this.mark(f, r, v);
  },
  mark(f, r, v) {
    const base = app.base[f.key];
    const dirty = base !== undefined && String(v) !== String(base) && !(f.type === 'float' && Math.abs(+v - +base) < 1e-9);
    r.classList.toggle('dirty', dirty);
    const label = app.baseKind === 'default' ? 'default' : 'launch value';
    const bt = qs('.reset', r); bt.title = `Reset to ${label}${base !== undefined && base !== '' && typeof base !== 'object' ? ` (${f.type === 'voice' ? ((app.voices.find((x) => x.path === base) || {}).name || 'built-in') : String(base).slice(0, 40)})` : ''}`;
    if (f.restart) { const s = qs('.lab small', r); s.textContent = dirty ? `Takes effect on next launch · queued: ${v}` : (HELP.whisper_model); }
  },
  voiceDot(r) {
    const t = app.health && app.health.tts; const dot = qs('.voicebtn i', r); if (!dot) return;
    dot.className = t && t.voice_ok === false ? 'bad' : (t && t.ready === false ? 'wait' : '');
    dot.title = t && t.voice_ok === false ? 'Voice file failed — see System' : (t && t.ready ? 'conditioned' : 'loading');
  },
  voiceList(f, r) {
    const pop = qs('.pop', r); const cur = app.values.voice_wav || '';
    const files = app.voices.filter((v) => v.path), builtin = app.voices.find((v) => !v.path);
    pop.innerHTML = `<div class="caps">voices/ · ${files.length} file${files.length === 1 ? '' : 's'}</div>` +
      files.map((v) => `<button class="vitem" role="option" data-path="${esc(v.path)}" aria-selected="${v.path === cur}"><span>${esc(v.name)}</span><span class="st">${v.path === cur ? icon('check') : ''}</span></button>`).join('') +
      (files.length ? '' : '<div class="mempty">No voice clips (wav, mp3, flac, ogg) under voices/ yet. Drop a 5–15 s clip there and reopen.</div>') +
      (builtin ? `<div class="sep"></div><button class="vitem" role="option" data-path="" aria-selected="${cur === ''}"><span>${esc(builtin.name)}</span><span class="st">${cur === '' ? icon('check') : ''}</span></button>` : '');
    qsa('.vitem', pop).forEach((b) => b.onclick = () => { this.paint(f, r, b.dataset.path); this.queue(f.key, b.dataset.path, 0); this.closePop(); qs('.voicebtn', r).focus(); });
  },
  closePop() { qsa('.pop.on').forEach((p) => { p.classList.remove('on'); const b = qs('.voicebtn', p.parentElement); if (b) b.setAttribute('aria-expanded', 'false'); }); },
  queue(key, value, delay) {
    clearTimeout(this.timers[key]);
    app.values[key] = value;
    this.timers[key] = setTimeout(() => { delete this.timers[key]; this.sent[key] = value; engine.applySettings({ [key]: value }); if (key === 'theme' || key === 'text_size' || key === 'reduced_motion') applyAppearance(app.values); }, delay);
    this.presetState(); this.sub();
  },
  set(key, value, send) { const f = this.field(key); if (!f || value === undefined) return; this.paint(f, this.rows[key], value); if (send) this.queue(key, value, 0); },
  resetSection(sec) {
    const batch = {};
    for (const f of app.schema.fields.filter((x) => x.section === sec)) { const b = app.base[f.key]; if (b === undefined) continue; if (String(app.values[f.key]) !== String(b)) { batch[f.key] = b; this.paint(f, this.rows[f.key], b); app.values[f.key] = b; } }
    if (Object.keys(batch).length) { Object.assign(this.sent, batch); engine.applySettings(batch); applyAppearance(app.values); }
    this.presetState(); this.sub();
  },
  sync(values, initial) {
    for (const f of app.schema.fields) { const r = this.rows[f.key]; if (!r || values[f.key] === undefined) continue; if (this.timers[f.key] && !initial) continue; if (r.contains(document.activeElement) && !initial) continue; this.paint(f, r, values[f.key]); }
    this.classicOnly(); this.backendRows(); this.presetState(); this.sub();
  },
  // A18: brain rows follow the backend (Ollama rows or LM Studio rows); model fields suggest what that backend has
  backendRows() {
    const be = app.values.llm_backend || 'ollama';
    qsa('#tune-sections .row[data-backend]').forEach((r) => { r.hidden = r.dataset.backend !== be; });
  },
  brainModels(llm) {
    if (!llm || !Array.isArray(llm.models)) return;
    let dl = $('dl-brain-models');
    if (!dl) { dl = document.createElement('datalist'); dl.id = 'dl-brain-models'; document.body.appendChild(dl); }
    const key = llm.models.join('|'); if (dl.dataset.k === key) return; dl.dataset.k = key;
    dl.innerHTML = llm.models.map((m) => `<option value="${esc(m)}">`).join('');
  },
  echo(m) {
    const values = m.values || {};
    if (this.awaitingDefaults) { this.awaitingDefaults = false; app.base = { ...values }; app.baseKind = 'default'; toasts.show('ok', 'Settings reset', 'Every setting is back to its default.'); }
    // rejected values: we sent it, the server echoed something else, and it's not in `applied`
    for (const [k, v] of Object.entries(this.sent)) {
      const f = this.field(k); if (!f || !this.rows[k]) { delete this.sent[k]; continue; }
      const echoed = values[k]; const applied = m.applied && k in m.applied;
      const same = f.type === 'float' || f.type === 'int' ? Math.abs(+echoed - +v) <= (+f.step || 0.001) : String(echoed) === String(v);
      const small = qs('.lab small', this.rows[k]);
      if (!same && !applied && String(app.values[k]) === String(v)) { small.textContent = f.min != null ? `Not accepted — must be ${f.min} to ${f.max}` : 'Not accepted — kept the previous value'; small.classList.add('bad'); }
      else if (small.classList.contains('bad')) { small.classList.remove('bad'); small.textContent = this.helpOf(f); }
      delete this.sent[k];
    }
    app.values = { ...app.values, ...values };
    this.sync(values, false);
    applyAppearance(app.values);
    audioDev.remote(m.applied || {});
    const ap = m.applied || {};
    // a hot swap starts with this echo (the server called set_engine before echoing); a full restart shows up in health
    if ('tts_engine' in ap && !('tts_device' in ap) && !(this.job && this.job.to === app.values.tts_engine) && ((app.health || {}).tts || {}).engine !== app.values.tts_engine)
      this.job = { to: app.values.tts_engine, t0: performance.now(), hot: true, from: ((app.health || {}).tts || {}).engine || '' };
    this.state();
    rail.refresh();
  },
  classicOnly() {
    const classic = app.values.tts_engine === 'classic';
    for (const k of ['exaggeration', 'cfg_weight']) { const r = this.rows[k]; if (!r) continue; r.classList.toggle('disabled', !classic); qsa('input', r).forEach((i) => { i.disabled = !classic; }); }
  },
  presetState() {
    const P = { snappy: { first_chunk_chars: 6, later_chunk_chars: 50, prebuffer_ms: 140, max_tokens: 120, silence_ms: 350 }, natural: { first_chunk_chars: 8, later_chunk_chars: 60, prebuffer_ms: 200, max_tokens: 160, silence_ms: 400 }, thoughtful: { first_chunk_chars: 14, later_chunk_chars: 90, prebuffer_ms: 300, max_tokens: 260, silence_ms: 600 } };
    const all = { ...this.presets, ...P };
    const match = Object.keys(all).find((p) => Object.entries(all[p]).every(([k, v]) => String(app.values[k]) === String(v)));
    qsa('#presets button, #presets-user .pbtn').forEach((b) => { const on = match ? b.dataset.p === match : b.dataset.p === this.lastPreset; b.setAttribute('aria-pressed', String(on)); b.classList.toggle('dirty', on && !match); b.title = on && !match ? 'Values have drifted from this preset' : ''; });
  },
  // D2 §7 Tune: loading = the voice engine switching / restarting (live elapsed, ETA from the last real switch);
  // error = a hot-swap failed (two fixes: try again / keep the engine that's running). A refused value stays on its row.
  job: null, tick: null,
  voice(t) {                       // every health message
    if (!t) return;
    const j = this.job;
    if (t.swapping && (!j || j.to !== t.swapping)) this.job = { to: t.swapping, t0: performance.now(), hot: true, from: t.engine };
    else if (!j && app.health && app.health.ready && t.alive && !t.ready) this.job = { to: t.engine, t0: performance.now(), hot: false, from: t.engine };   // restart (device change, refresh)
    else if (j && t.swap_error && t.swap_error.to === j.to) { this.job = null; this.failed = { ...t.swap_error, from: t.engine }; }
    else if (j && !t.swapping && t.ready && t.alive && t.engine === j.to) {
      const took = (performance.now() - j.t0) / 1000; const eta = store.get('ora.engineLoadS', {}); eta[(j.hot ? '' : 'restart:') + j.to] = +took.toFixed(1); store.set('ora.engineLoadS', eta);
      this.job = null; this.failed = null;
    } else if (!j && app.health && app.health.ready && t.alive === false) { /* a crash, not a switch — System shows it */ }
    // reopened after a failed switch: the setting names the engine that never loaded
    if (!this.job && !this.failed && t.swap_error && !t.swapping && t.engine !== t.swap_error.to && app.values.tts_engine === t.swap_error.to) this.failed = { ...t.swap_error, from: t.engine };
    if (this.failed && !this.job && (t.engine === this.failed.to || app.values.tts_engine === t.engine)) this.failed = null;
    this.state();
  },
  failed: null,
  state() {
    const box = $('tune-state'); if (!box) return;
    const j = this.job, name = (k) => (k ? k[0].toUpperCase() + k.slice(1) : '—');
    clearInterval(this.tick); this.tick = null;
    if (j) {
      const eta = store.get('ora.engineLoadS', {})[(j.hot ? '' : 'restart:') + j.to];
      const s0 = (performance.now() - j.t0) / 1000;
      box.innerHTML = stateBlock({ kind: 'loading', title: j.hot ? `Switching the voice to ${name(j.to)}` : 'Restarting the voice engine', count: ' ', prog: eta ? Math.min(96, s0 / eta * 100) : null,
        why: j.hot && j.from && j.from !== j.to ? `Loading ${name(j.to)} weights · ${name(j.from)} keeps talking until it’s ready` : 'ORA answers in text until the voice is back' });
      const n = qs('.st-n', box), bar = qs('.prog i', box), pb = qs('.prog', box);
      const draw = () => {                       // tick the figures in place — re-rendering would replay the block's entrance
        const s = (performance.now() - j.t0) / 1000;
        n.textContent = `${s.toFixed(1)}${eta ? ` / ~${Math.round(eta)}` : ''} s`;
        if (bar) { const v = Math.min(96, s / eta * 100); bar.style.width = v.toFixed(1) + '%'; pb.setAttribute('aria-valuenow', String(Math.round(v))); }
      };
      draw(); this.tick = setInterval(draw, 200); return;
    }
    if (this.failed) {
      const f = this.failed;
      box.innerHTML = stateBlock({ kind: 'err', title: `Couldn’t switch the voice to ${name(f.to)}`, why: `Still on ${name(f.from)}. Nothing else changed.`, cause: `${f.error} · ${f.at}`,
        acts: [{ id: 'ts-again', label: 'Try again', icon: 'refresh', primary: true, retry: true, kbd: 'R' }, { id: 'ts-keep', label: `Keep ${name(f.from)}`, ghost: true }] });
      // the setting already reads the failed engine; re-sending it alone changes nothing, so step back then forward
      wire({ 'ts-again': () => { const to = f.to, from = f.from; this.failed = null; engine.applySettings({ tts_engine: from }); setTimeout(() => engine.applySettings({ tts_engine: to }), 400); this.state(); },
        'ts-keep': () => { const from = f.from; this.failed = null; this.set('tts_engine', from, true); this.state(); } });
      return;
    }
    box.innerHTML = '';
  },
  filter() {
    const q = $('filter').value.trim().toLowerCase(); let any = false;
    qsa('#tune-sections .row').forEach((r) => { const hit = !q || r.textContent.toLowerCase().includes(q) || (r.dataset.key || '').includes(q); r.style.display = hit ? '' : 'none'; if (hit) any = true; });
    qsa('#tune-sections .sect').forEach((s) => { const vis = qsa('.row', s).some((r) => r.style.display !== 'none'); s.style.display = vis || !q ? '' : 'none'; if (q && vis && s.dataset.section === 'advanced') { qs('#adv', s).classList.add('open'); qs('#advt', s).setAttribute('aria-expanded', 'true'); } });
    const nm = $('tune-nomatch'); nm.hidden = any || !q;
    if (!nm.hidden) {
      nm.innerHTML = stateBlock({ title: `No settings match “${$('filter').value.trim()}”`, why: 'Try one word — “voice”, “glass”, “budget”. Every setting’s name and description is searched.', acts: [{ id: 'tune-clear', label: 'Clear filter', icon: 'x' }] });
      $('tune-clear').onclick = () => { $('filter').value = ''; this.filter(); $('filter').focus(); };
    }
  },
  sub() { if (!app.schema) return; const n = Object.values(this.rows).filter((r) => r.classList.contains('dirty')).length; if (dock.tab === 'tune') $('dock-sub').textContent = n ? `live · ${n} changed` : 'live'; },
};
