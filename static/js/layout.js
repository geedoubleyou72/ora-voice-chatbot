import { $, clamp, icon, params, qsa, store } from '/static/js/util.js';
import { advisorPane } from '/static/js/panes/advisor.js';
import { memoryPane } from '/static/js/panes/memory.js';
import { systemPane } from '/static/js/panes/system.js';
import { tune } from '/static/js/panes/tune.js';
import { stageUI } from '/static/js/stage.js';
// ============================================================================
// LAYOUT (A5 D4 step 2, D2 §2) — two views (Talk ⇄ Workflows, F) and four dock panels.
// Talk: transcript · stage · dock. Workflows: library · canvas · inspector; a panel key opens
// that panel in the inspector's column, the same key brings the inspector back.
// `[` hides the left column, `]` the right one — per view. Widths drag-resizable (Talk).
// Persisted to localStorage["ora.layout"] at once and to settings.json (_appearance.layout)
// through the appearance save, so it survives a cleared browser too.
// Breakpoint widths live in css/shell.css; a dragged width overrides them (--tx-w-user / --dock-w-user).
// ============================================================================
const TABS = ['advisor', 'tune', 'memory', 'system'], NAMES = { advisor: 'Advisor', tune: 'Tune', memory: 'Memory', system: 'System' };
export const dock = {
  TABS, MIN: 360, MAX: 640, TX_MIN: 320, TX_MAX: 520,
  view: 'talk', tab: 'tune', fpanel: null, auto: false,
  off: { talk: { left: false, right: false }, flows: { left: false, right: false } },
  w: null, txW: null,
  get collapsed() { return this.off[this.view].right; },
  init() {
    const old = store.get('ora.dock', {});                       // pre-D4 key: { w, collapsed, tab }
    this.load(store.get('ora.layout', null) || { tab: old.tab, w: old.w, off: { talk: { right: !!old.collapsed } } });
    if (TABS.includes(params.get('tab'))) this.tab = params.get('tab');
    if (params.get('collapsed') === '1') this.off.talk.right = true;
    if (params.get('view') === 'flows') this.view = 'flows';
    qsa('.tab').forEach((t) => t.onclick = () => this.tabClick(t.dataset.tab));
    qsa('#viewseg [data-view]').forEach((b) => b.onclick = () => this.setView(b.dataset.view));
    $('collapse').onclick = () => this.collapse(!this.collapsed);
    $('tx-hide').onclick = () => this.left(true);
    this.drag($('gutter'), 'dock'); this.drag($('gutter-tx'), 'tx');
    window.addEventListener('resize', () => this.fit());
    this.apply(false); this.switch(this.tab, true); this.fit();
  },
  load(st) {
    if (!st || typeof st !== 'object') return;
    if (TABS.includes(st.tab)) this.tab = st.tab;
    if (st.view === 'talk' || st.view === 'flows') this.view = st.view;
    if (st.w) this.w = clamp(+st.w, this.MIN, this.MAX);
    if (st.txW) this.txW = clamp(+st.txW, this.TX_MIN, this.TX_MAX);
    for (const v of ['talk', 'flows']) for (const s of ['left', 'right']) if (st.off && st.off[v] && typeof st.off[v][s] === 'boolean') this.off[v][s] = st.off[v][s];
  },
  // settings.json copy arrives with the hello (stageUI.init); it wins over this browser's copy
  fromSettings(st) { if (!st) return; this.load(st); this.apply(false); this.switch(this.tab, true); },
  state() { return { v: 1, view: this.view, tab: this.tab, w: this.w, txW: this.txW, off: this.off }; },
  apply(save = true) {
    const h = document.documentElement, off = this.off[this.view];
    h.dataset.view = this.view;
    h.toggleAttribute('data-left-off', off.left); h.toggleAttribute('data-right-off', off.right);
    if (this.view === 'flows' && this.fpanel) h.dataset.fpanel = this.fpanel; else delete h.dataset.fpanel;
    if (this.w) h.style.setProperty('--dock-w-user', this.w + 'px'); else h.style.removeProperty('--dock-w-user');
    if (this.txW) h.style.setProperty('--tx-w-user', this.txW + 'px'); else h.style.removeProperty('--tx-w-user');
    qsa('#viewseg [data-view]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.view === this.view)));
    const showPanel = this.view === 'talk' || !!this.fpanel;
    qsa('.tab').forEach((t) => t.setAttribute('aria-selected', String(showPanel && !off.right && t.dataset.tab === (this.view === 'flows' ? this.fpanel : this.tab))));
    const hidden = off.right, what = this.view === 'flows' ? (this.fpanel ? 'panel' : 'inspector') : 'panel';
    $('collapse').setAttribute('aria-pressed', String(hidden)); $('collapse').title = `${hidden ? 'Show' : 'Hide'} ${what} (])`; $('collapse').setAttribute('aria-label', `${hidden ? 'Show' : 'Hide'} ${what}`);
    $('collapse').innerHTML = icon(hidden ? 'expand' : 'collapse', 'i');
    $('dock').setAttribute('aria-hidden', String(!(showPanel && !hidden)));
    $('insp').setAttribute('aria-hidden', String(!(this.view === 'flows' && !this.fpanel && !hidden)));
    $('tx').setAttribute('aria-hidden', String(this.view !== 'talk' || off.left));
    if (save) this.save();
  },
  save() {
    const st = this.state(); store.set('ora.layout', st);
    // never before the hello: pushing the default appearance would overwrite his saved one
    if (stageUI.ready) { stageUI.ap.layout = st; stageUI.push(false); }
  },
  // panel keys / tabs: Talk → open (or hide if it is already open); Workflows → swap into the inspector column
  tabClick(name) {
    if (this.view === 'talk' && name === this.tab && !this.collapsed) return this.collapse(true);
    if (this.view === 'flows' && name === this.fpanel && !this.collapsed) { this.fpanel = null; return this.apply(); }
    this.switch(name);
  },
  switch(name, silent) {
    if (!TABS.includes(name)) return;
    this.tab = name;
    if (this.view === 'flows' && !silent) this.fpanel = name;
    qsa('.pane').forEach((p) => p.classList.toggle('on', p.id === 'pane-' + name));
    $('dock-title').textContent = NAMES[name];
    if (!silent) this.off[this.view].right = false;
    this.apply(!silent);
    if (name === 'memory') memoryPane.open();
    if (name === 'tune') tune.sub();
    if (name === 'system') { systemPane.sub(); systemPane.flush(); }
    if (name === 'advisor') advisorPane.sub();
  },
  collapse(on, save = true) { this.off[this.view].right = on; if (save) this.auto = false; this.apply(save); },
  left(on) { this.off[this.view].left = on; this.apply(); },
  toggleLeft() { this.left(!this.off[this.view].left); },
  setView(v) {
    if (v !== 'talk' && v !== 'flows') return;
    if (v === this.view) return;
    this.view = v; if (v === 'talk') this.fpanel = null;
    this.apply();
    stageUI.pause(v === 'flows');
  },
  toggleView() { this.setView(this.view === 'talk' ? 'flows' : 'talk'); },
  // a window narrower than the D2 minimum (1280) drops the dock until it widens again
  fit() {
    if (innerWidth < 1180 && !this.off.talk.right) { this.auto = true; this.off.talk.right = true; this.apply(false); }
    else if (innerWidth >= 1180 && this.auto) { this.auto = false; this.off.talk.right = false; this.apply(false); }
  },
  drag(g, which) {
    const isDock = which === 'dock', min = isDock ? this.MIN : this.TX_MIN, max = isDock ? this.MAX : this.TX_MAX;
    const cur = () => (isDock ? this.w : this.txW) || $(isDock ? 'dock' : 'tx').getBoundingClientRect().width;
    const set = (px) => { const v = clamp(Math.round(px), min, max); if (isDock) this.w = v; else this.txW = v; document.documentElement.style.setProperty(isDock ? '--dock-w-user' : '--tx-w-user', v + 'px'); };
    g.addEventListener('pointerdown', (e) => {
      if (this.view !== 'talk') return; e.preventDefault(); g.setPointerCapture(e.pointerId); g.classList.add('drag'); $('shell').classList.add('dragging');
      const x0 = e.clientX, w0 = cur();
      const mv = (ev) => set(isDock ? w0 + (x0 - ev.clientX) : w0 + (ev.clientX - x0));
      const up = () => { g.removeEventListener('pointermove', mv); g.removeEventListener('pointerup', up); g.classList.remove('drag'); $('shell').classList.remove('dragging'); this.apply(); };
      g.addEventListener('pointermove', mv); g.addEventListener('pointerup', up);
    });
    g.addEventListener('dblclick', () => { if (isDock) this.w = null; else this.txW = null; this.apply(); });   // back to the breakpoint width
    g.addEventListener('keydown', (e) => {
      const grow = isDock ? 'ArrowLeft' : 'ArrowRight', shrink = isDock ? 'ArrowRight' : 'ArrowLeft';
      if (e.key === grow) { set(cur() + 16); this.apply(); e.preventDefault(); }
      if (e.key === shrink) { set(cur() - 16); this.apply(); e.preventDefault(); }
    });
  },
};
