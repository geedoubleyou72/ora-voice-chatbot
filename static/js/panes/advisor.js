import { $, clamp, esc, fmtMs, fmtS, icon, params, qsa, whenLabel } from '/static/js/util.js';
import { LABELS, tune } from '/static/js/panes/tune.js';
import { app } from '/static/js/bus.js';
import { copyText } from '/static/js/notify.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { keys } from '/static/js/keys.js';
import { put, stateBlock, wire } from '/static/js/states.js';

// A18 R2: every line names the server that runs the brain (Ollama by default, or LM Studio)
let SRV = 'LM Studio';
const OL = () => SRV === 'Ollama';
const DOWN_WHY = () => (OL() ? 'ORA is trying to start it — if it stays down, check Tune › Advanced › Ollama program path. Ears and voice are fine.'
  : 'Start its server and load a model. Ears and voice are fine.');
const NONE_TXT = () => (OL() ? 'No brain model in Ollama — in a terminal: ollama pull qwen3.5:9b' : 'No model loaded in LM Studio');
// ============================================================================
// ADVISOR PANE — verdict / resources / model / recommended settings / brain server (Ollama / LM Studio) / measured
// Rendered from the `advisor` message; skeleton until the first one arrives.
// ============================================================================
export const gb = (v, d = 1) => (v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(d));
// nominal size the way the id names it ("7b" in qwen2.5-7b… → 7B); falls back to rounded params
export const nomB = (id, p) => { const m = /(\d+(?:\.\d+)?)b(?![a-z0-9])/i.exec(String(id || '')); return m ? m[1] + 'B' : p != null ? Math.round(p) + 'B' : ''; };

export const advisorPane = {
  m: null, sub_: '',
  init() {
    const sk = '<div class="sk-row"><div class="sk"></div><div class="sk"></div><div class="sk"></div></div>';
    for (const id of ['adv-verdict', 'adv-res', 'adv-model', 'adv-picks', 'adv-recs', 'adv-lm', 'adv-meas']) $(id).innerHTML = sk;
    $('adv-verdict').classList.add('loading');
  },
  sub() { if (dock.tab !== 'advisor') return; $('dock-sub').textContent = this.m ? (this.m.busy ? 'measuring…' : this.sub_) : 'waiting for the first measurement'; },
  label(key) { const f = app.schema && app.schema.fields.find((x) => x.key === key); return f ? tune.labelOf(f) : LABELS[key] || key.replace(/_/g, ' '); },
  render(m) {
    this.m = m;
    const model = m.model || {}, prof = m.profile || {}, recs = m.recs || {}, res = m.resources || {}, bench = m.bench || {};
    SRV = m.server || model.server || recs.server || 'LM Studio';
    if ($('adv-lm-h')) $('adv-lm-h').textContent = SRV;
    const ok = model.ok !== false;
    this.sub_ = ok ? `${prof.verdict || 'unknown'}${bench.at ? ' · measured ' + whenLabel(bench.at) : ''}` : `${SRV} isn’t answering`;
    this.sub();
    $('adv-when').textContent = m.last_autotune && m.last_autotune.at ? `auto-tuned ${whenLabel(m.last_autotune.at)}` : (m.auto ? 'auto-tune on' : 'auto-tune off');
    // D2 §7 Advisor: empty = no model loaded; loading = Measuring n / 5; error = the brain's server down (verdict) or GPU unreadable (top)
    const noModel = !m.busy && (!ok || !(model.current || {}).id);   // the verdict slot already says why — no placeholder cards below it
    for (const id of ['adv-model', 'adv-model-h', 'adv-sec-recs', 'adv-sec-lm']) $(id).hidden = noModel;
    this.gpuState(res.gpu || {});
    this.verdict(m, ok);
    this.resources(res, model);
    this.model(model, bench, recs, prof, ok);
    this.picks(recs.picks || [], ok);
    this.recs(recs, m);
    this.lm(recs.lmstudio || []);
    this.measured(prof.measured || {});
  },
  gpuState(g) {
    const bad = !g.ok && g.name !== 'cpu' && !!g.error;
    put($('adv-state'), bad ? stateBlock({ kind: 'err', title: 'Can’t read GPU memory', why: 'VRAM figures are paused; CPU and RAM are still live. Nothing has been changed.', cause: g.error,
      acts: [{ id: 'as-retry', label: 'Retry', icon: 'refresh', primary: true, retry: true, kbd: 'R' }] }) : '');
    wire({ 'as-retry': (e) => this.measure(e.currentTarget) });
  },
  measure(btn) { engine.advisorRun(); if (this.m) this.m.busy = true; if (btn) { btn.disabled = true; btn.innerHTML = `${icon('refresh')}Measuring…`; } this.sub(); },
  // loading: the server pushes phase {step, of} after each stage of a pass (advisor.run)
  measuring(m) {
    const ph = m.phase || {}, step = ph.step || 0, of = ph.of || 5, res = m.resources || {}, g = res.gpu || {}, cur = (m.model || {}).current || {}, b = m.bench || {};
    const st = (n) => (step > n ? 'done' : step === n ? 'live' : 'todo');
    const fresh = (n) => step > n;                        // the payload's figure is from this pass
    const checks = [
      { state: st(1), label: 'VRAM', detail: fresh(1) && g.ok ? `${gb(g.used_gb ?? (g.total_gb - g.free_gb))} GB used · ${gb(g.free_gb)} GB free` : step === 1 ? 'reading CPU, RAM and GPU' : '' },
      { state: st(2), label: 'Model', detail: fresh(2) ? (cur.id || 'none loaded') : step === 2 ? `asking ${SRV}` : '' },
      { state: st(3), label: 'First token', detail: fresh(3) && b.ok ? `${fmtMs(b.ttft_ms)} ms` : step === 3 ? 'quick test' : '', num: fresh(3) && b.ok && b.tok_s != null ? `${gb(b.tok_s)} tok/s` : '' },
      { state: st(4), label: 'Fit', detail: fresh(4) ? `${(m.profile || {}).verdict || '—'}${(m.recs || {}).tier ? ' · ' + m.recs.tier : ''}` : '' },
      { state: st(5), label: 'Settings', detail: step === 5 ? (m.auto ? 'applying the recommendation' : 'auto-tune off — nothing applied') : '' },
    ];
    return stateBlock({ kind: 'loading', title: `Measuring${fresh(2) && cur.id ? ' ' + cur.id : ''}`, count: step ? `${step} / ${of}` : '', prog: step ? (step - .5) / of * 100 : 4, checks });
  },
  verdict(m, ok) {
    const v = $('adv-verdict'); v.classList.remove('loading');
    const model = m.model || {};
    if (m.busy) { v.className = 'verdict-slot'; put(v, this.measuring(m)); return; }
    if (ok && !(model.current || {}).id) {
      v.className = 'verdict-slot';
      delete v.dataset.h;
      v.innerHTML = stateBlock({ title: NONE_TXT(), why: (OL() ? 'Pull one' : 'Load one') + ' and Advisor measures it within ten seconds — fit, speed, and the settings to use.',
        acts: [{ id: 'adv-measure', label: 'Measure now', icon: 'gauge' }] });
      $('adv-measure').onclick = (e) => this.measure(e.currentTarget); return;
    }
    if (!ok) {
      v.className = 'verdict-slot';
      delete v.dataset.h;
      v.innerHTML = stateBlock({ kind: 'err', title: `${SRV} isn’t answering`, why: DOWN_WHY(), cause: model.error || (m.bench || {}).error || '',
        acts: [{ id: 'adv-measure', label: 'Retry', icon: 'refresh', primary: true, retry: true, kbd: 'R' }] });
      $('adv-measure').onclick = (e) => this.measure(e.currentTarget); return;
    }
    const prof = m.profile || {}, cur = (m.model || {}).current || {}, verdict = ok ? (prof.verdict || 'unknown') : 'error';
    const word = { fits: 'Fits', tight: 'Tight', starving: 'Starving', 'no-gpu': 'No GPU', unknown: 'Unknown', error: 'Brain offline' }[verdict] || verdict;
    delete v.dataset.h;
    v.className = 'group verdict ' + (['fits', 'tight', 'starving'].includes(verdict) ? verdict : '');
    const tier = (m.recs || {}).tier;
    const tierTag = tier && ok ? `<span class="tag ${tier === 'fast' ? 'ok' : tier === 'survival' ? 'err' : ''}" title="Recommendation tier">${esc(tier)}</span>` : '';
    const params = nomB(cur.id, cur.params_b), quant = cur.quant ? String(cur.quant).split('_')[0] : '';
    const sumBits = ok ? [[params, quant].filter(Boolean).join(' '), cur.est_vram_gb != null ? `${gb(cur.est_vram_gb)} GB est` : '', prof.free_gb != null ? `${gb(prof.free_gb)} GB free` : '', prof.tok_s != null ? `${gb(prof.tok_s)} tok/s` : ''].filter(Boolean) : [];
    const reasons = ok ? (prof.reasons || []) : [];
    const la = m.last_autotune;
    const foot = la && la.at ? `last auto-tune ${whenLabel(la.at)} · ${esc(la.model || '')}${la.tier ? ' · ' + esc(la.tier) : ''}` : 'no auto-tune yet';
    v.innerHTML = `<div class="v-top">
      <div class="v-word">${esc(word)}</div>
      <div class="v-tier">${tierTag}</div>
      <div class="v-sum">${sumBits.length ? esc(sumBits.join(' · ')) : 'nothing measured yet'}</div>
      ${reasons.length ? `<ul class="v-reasons">${reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}
      <div class="v-acts"><button class="btn sm" id="adv-measure">${icon('refresh')}Measure again</button><span class="caps plain">${foot}</span></div>
    </div>
    <div class="row auto"><div class="lab"><b>Auto-tune</b></div><div class="ctl"><button class="sw" role="switch" aria-checked="${m.auto ? 'true' : 'false'}" aria-label="Auto-tune" id="adv-auto"></button></div><small class="help">When on, ORA re-measures whenever ${esc(SRV)}’s live model changes and applies the recommended settings — except the ones you’ve set by hand.</small></div>`;
    $('adv-measure').onclick = (e) => this.measure(e.currentTarget);
    $('adv-auto').onclick = () => { const on = $('adv-auto').getAttribute('aria-checked') !== 'true'; $('adv-auto').setAttribute('aria-checked', String(on)); engine.advisorAuto(on); };
  },
  resources(res, model) {
    const cpu = res.cpu || {}, ram = res.ram || {}, g = res.gpu || {}, ora = res.ora || {};
    const bar = (pct, cls = 'u', hot) => `<div class="vram ${hot || ''}"><i class="${cls}" style="width:${clamp(pct, 0, 100).toFixed(1)}%"></i></div>`;
    const cpuPct = cpu.percent != null ? +cpu.percent : null, ramPct = ram.percent != null ? +ram.percent : (ram.total_gb ? (1 - ram.free_gb / ram.total_gb) * 100 : null);
    let out = `<div class="res"><div class="res-h"><span class="caps">cpu</span><span class="mono" title="${esc(cpu.name || '')}"><b>${cpuPct == null ? '—' : Math.round(cpuPct) + '%'}</b> · ${cpu.cores ? cpu.cores + ' cores · ' : ''}${esc(cpu.name || 'unknown')}</span></div>${bar(cpuPct || 0, 'u', cpuPct > 85 ? 'hot' : '')}</div>`;
    out += `<div class="res"><div class="res-h"><span class="caps">ram</span><span class="mono"><b>${gb(ram.free_gb)} GB free</b> of ${gb(ram.total_gb, 0)} GB</span></div>${bar(ramPct || 0, 'u', ramPct > 90 ? 'hot' : '')}</div>`;
    if (g.ok) {
      const total = +g.total_gb || 0, oraGb = +ora.total_gb || 0, used = g.used_gb != null ? +g.used_gb : total - (+g.free_gb || 0);
      const other = Math.max(0, used - oraGb), free = Math.max(0, total - used);
      const pct = (x) => (total ? clamp(x / total * 100, 0, 100).toFixed(1) : 0);
      const hot = free < 1 ? 'full' : free < 2 ? 'hot' : '';
      out += `<div class="res"><div class="res-h"><span class="caps">vram</span><span class="mono" title="${esc(g.name || '')}"><b>${gb(used)} GB used</b> of ${gb(total, 0)} GB · ${gb(free)} free</span></div>
        <div class="vram ${hot}" title="ORA ${gb(oraGb)} GB · ${esc(SRV)} + other ${gb(other)} GB · free ${gb(free)} GB"><i class="o" style="width:${pct(oraGb)}%"></i><i class="l" style="width:${pct(other)}%"></i></div>
        <div class="legend"><span><i style="background:var(--accent)"></i>ORA ${gb(oraGb)}${ora.tts_gb != null ? ` (voice ${gb(ora.tts_gb)} · ears ${gb(ora.stt_gb)})` : ''}</span><span><i style="background:var(--series-3)"></i>${esc(SRV)} + other ${gb(other)}</span><span><i style="background:rgba(0,0,0,.3);border:1px solid var(--line-strong)"></i>free ${gb(free)}</span></div></div>`;
      $('adv-res-sub').textContent = g.name || '';
    } else {
      out += `<div class="res"><div class="res-h"><span class="caps">vram</span><span class="mono">${g.name === 'cpu' ? 'no CUDA device — everything runs on the CPU' : g.error ? 'paused — see above' : 'GPU not available'}</span></div></div>`;
      $('adv-res-sub').textContent = '';
    }
    $('adv-res').innerHTML = out;
  },
  model(model, bench, recs, prof, ok) {
    const cur = model.current || {};
    if (!ok) { $('adv-model').innerHTML = `<div class="mempty">${esc(SRV)} isn’t answering, so there is no model to read. ${esc(DOWN_WHY())}</div>`; $('adv-model-sub').textContent = ''; return; }
    if (!cur.id) { $('adv-model').innerHTML = `<div class="mempty">${esc(NONE_TXT())}. Then measure again.</div>`; $('adv-model-sub').textContent = ''; return; }
    const budget = recs.budget_gb, est = cur.est_vram_gb;
    const estCls = budget != null && est != null ? (est > budget ? 'over' : est > budget * .85 ? 'near' : '') : '';
    const facts = [
      ['params', cur.params_b != null ? `${(+cur.params_b).toFixed(1)}B` : '—'], ['quant', cur.quant || '—'], ['context', cur.ctx ? fmtMs(cur.ctx) : '—'],
      ['est vram', `<b class="${estCls}">${gb(est)}${budget != null ? ` / ${gb(budget)} GB` : ' GB'}</b>`, true],
      ['first tok', bench.ok ? `${fmtMs(bench.ttft_ms)} ms` : '—'], ['speed', bench.ok ? `${gb(bench.tok_s)} tok/s` : '—'],
    ];
    let out = `<div class="mdl"><div class="mdl-id">${esc(cur.id)}${cur.loaded ? '<span class="tag ok">loaded</span>' : '<span class="tag warn">not loaded</span>'}</div>
      <div class="facts">${facts.map(([k, v, raw]) => `<span><i>${k}</i>${raw ? v : `<b>${esc(v)}</b>`}</span>`).join('')}</div>${bench.ok === false && bench.error ? `<div class="mempty" style="padding:0">Bench failed — ${esc(bench.error)}</div>` : ''}</div>`;
    const s = recs.suggest;
    if (s && s.id) {
      out += `<div class="suggest"><b>${icon('sparkles')}${OL() ? 'Use' : 'Load'} ${esc(s.id)} instead</b><span class="mono">${nomB(s.id, s.params_b)}${s.quant ? ' ' + esc(s.quant) : ''} · est ${gb(s.est_gb)} GB · ${esc(s.fit || 'fits')}</span><button class="btn sm" id="adv-copy-suggest">${icon('copy')}Copy</button></div>`;
    }
    $('adv-model').innerHTML = out;
    if (s && s.id) $('adv-copy-suggest').onclick = (e) => copyText(s.id, e.currentTarget);
    $('adv-model-sub').textContent = bench.at ? `bench ${whenLabel(bench.at)} · ${bench.tokens || 0} tokens` : (model.native ? `${SRV} model list` : 'OpenAI-compatible API');
  },
  picks(picks, ok) {
    $('adv-picks-sub').textContent = picks.length ? `${picks.length} · sorted by fit` : '';
    if (!ok) { $('adv-picks').innerHTML = `<div class="mempty">Model list unavailable while ${esc(SRV)} is down.</div>`; return; }
    if (!picks.length) { $('adv-picks').innerHTML = `<div class="mempty">No models found in ${esc(SRV)}’s library.</div>`; return; }
    const fitTag = (f) => ({ fits: '<span class="tag ok">fits</span>', tight: '<span class="tag warn">tight</span>', no: '<span class="tag err">no fit</span>' })[f] || '<span class="tag">?</span>';
    $('adv-picks').innerHTML = `<ul class="picks">${picks.map((p) => `<li class="${p.fit === 'no' ? 'dim' : ''}">${fitTag(p.fit)}<span class="id" title="${esc(p.id)}">${esc(p.id)}</span><span class="tags">${p.current ? '<span class="tag cur">current</span>' : ''}${p.loaded && !p.current ? '<span class="tag">loaded</span>' : ''}</span><span class="sub">${p.params_b != null ? `${(+p.params_b).toFixed(1)}B` : '?B'} · ${esc(p.quant || '?')} · est ${gb(p.est_gb)} GB</span></li>`).join('')}</ul>`;
  },
  recs(recs, m) {
    const vals = recs.values || {}, why = recs.why || {}, cur = m.values || app.values || {}, over = Array.isArray(m.overrides) ? m.overrides : [];
    const keys = Object.keys(vals);
    if (!keys.length) { $('adv-recs').innerHTML = `<div class="mempty">No recommendations yet — measure first.</div>`; $('adv-recs-sub').textContent = ''; return; }
    const diff = keys.filter((k) => String(cur[k]) !== String(vals[k]));
    $('adv-recs-sub').textContent = `${recs.tier ? recs.tier + ' · ' : ''}${diff.length ? `${diff.length} to apply` : 'all applied'}`;
    const rows = keys.map((k) => {
      const same = String(cur[k]) === String(vals[k]), yours = over.includes(k);
      const chip = yours ? `<button class="chip yours" data-rel="${esc(k)}" title="Set by you — click to hand it back to the advisor" aria-label="${esc(this.label(k))}: set by you — hand back">${icon('lock')}yours</button>` : '';
      return `<div class="rec ${same ? 'same' : ''}" data-key="${esc(k)}"><div class="lab"><b>${esc(this.label(k))}${chip}</b>${why[k] ? `<small>${esc(why[k])}</small>` : ''}</div>
        <div class="vals">${same ? `<span class="same">already</span><b>${esc(vals[k])}</b>` : `<span>${esc(cur[k] ?? '—')}</span><span class="arr">→</span><b>${esc(vals[k])}</b>`}</div>
        <button class="btn sm" data-apply="${esc(k)}" ${same ? 'disabled' : ''}>Apply</button></div>`;
    }).join('');
    $('adv-recs').innerHTML = rows + `<div class="rec-foot"><button class="btn sm primary" id="adv-apply-all" ${diff.length ? '' : 'disabled'}>${icon('wand')}Apply all recommended</button><button class="btn sm ghost" id="adv-release-all" ${over.length ? '' : 'disabled'}>${icon('unlock')}Hand everything back to auto</button></div>`;
    qsa('#adv-recs [data-apply]').forEach((b) => b.onclick = () => { engine.advisorApply([b.dataset.apply]); b.classList.add('busy'); });
    qsa('#adv-recs [data-rel]').forEach((b) => b.onclick = () => { engine.advisorRelease([b.dataset.rel]); b.remove(); });
    $('adv-apply-all').onclick = () => { engine.advisorApply(null); $('adv-apply-all').classList.add('busy'); };
    $('adv-release-all').onclick = () => { engine.advisorRelease(null); $('adv-release-all').classList.add('busy'); };
  },
  lm(list) {
    if (!list.length) { $('adv-lm').innerHTML = `<div class="mempty">Nothing to change in ${esc(SRV)}.</div>`; return; }
    $('adv-lm').innerHTML = list.map((x, i) => `<div class="lm"><div><b>${esc(x.what)}</b>${x.where ? `<small class="where">${esc(x.where)}</small>` : ''}${x.why ? `<small>${esc(x.why)}</small>` : ''}</div><button class="icobtn" data-copy="${i}" title="Copy" aria-label="Copy: ${esc(x.what)}">${icon('copy')}</button></div>`).join('');
    qsa('#adv-lm [data-copy]').forEach((b) => b.onclick = () => copyText(list[+b.dataset.copy].what, b));
  },
  measured(meas) {
    const rows = Array.isArray(meas.rows) ? meas.rows : [];
    const pick = (r, ...ks) => { for (const k of ks) if (r && r[k] != null) return r[k]; return null; };
    if (!rows.length) { $('adv-meas').innerHTML = `<div class="mempty">No turns measured yet — talk to ORA and the last ten land here.</div>`; $('adv-meas-sub').textContent = 'last 10 turns · ms'; return; }
    const cols = [['stt', (r) => pick(r, 'stt_ms', 'stt')], ['first tok', (r) => pick(r, 'ttft_ms', 'ttft')], ['first audio', (r) => pick(r, 'first_audio_ms', 'aud')], ['total', (r) => pick(r, 'total_ms', 'total')], ['rtf', (r) => pick(r, 'rtf')], ['free GB', (r) => pick(r, 'vram_free_gb', 'free_gb')]];
    const median = (arr) => { const s = arr.filter((x) => x != null).map(Number).sort((a, b) => a - b); return s.length ? s[Math.floor((s.length - 1) / 2)] : null; };
    const fmt = (name, v) => v == null ? '—' : name === 'rtf' ? (+v).toFixed(2) : name === 'free GB' ? gb(v) : name === 'total' ? fmtS(v).replace(' s', '') : fmtMs(v);
    const meds = { stt: median(rows.map(cols[0][1])), 'first tok': meas.ttft_ms ?? median(rows.map(cols[1][1])), 'first audio': meas.first_audio_ms ?? median(rows.map(cols[2][1])), total: meas.total_ms ?? median(rows.map(cols[3][1])), rtf: meas.rtf ?? median(rows.map(cols[4][1])), 'free GB': meas.vram_free_gb ?? median(rows.map(cols[5][1])) };
    const cell = (name, v) => `<td class="${name === 'first audio' && v != null && v > 1000 ? 'over' : ''}">${fmt(name, v)}</td>`;
    $('adv-meas').innerHTML = `<table class="mt" aria-label="Last measured turns"><thead><tr><th>#</th>${cols.map(([n]) => `<th>${n === 'total' ? 'total s' : n}</th>`).join('')}</tr></thead><tbody>
      <tr class="med"><td>med</td>${cols.map(([n]) => cell(n, meds[n])).join('')}</tr>
      ${rows.slice(-10).map((r, i) => `<tr><td>${esc(pick(r, 'turn', 'n', 'id') ?? i + 1)}</td>${cols.map(([n, f]) => cell(n, f(r))).join('')}</tr>`).join('')}</tbody></table>`;
    $('adv-meas-sub').textContent = `last ${Math.min(10, rows.length)} of ${meas.n || rows.length} · ms`;
  },
};
