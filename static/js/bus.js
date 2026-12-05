import { $ } from '/static/js/util.js';
import { advisorPane } from '/static/js/panes/advisor.js';
import { composerEnabled } from '/static/js/events.js';
import { dock } from '/static/js/layout.js';
import { engine } from '/static/js/core.js';
import { interviewUI, memoryPane } from '/static/js/panes/memory.js';
import { keys } from '/static/js/keys.js';
import { rail, transport } from '/static/js/transport.js';
import { systemPane } from '/static/js/panes/system.js';
// ============================================================================
// APP STATE
// ============================================================================
export const app = {
  started: false, connected: false, hello: null, health: null, schema: null, values: {}, voices: [],
  base: {}, baseKind: 'launch', state: 'idle', turnCount: 0, firstRun: false, greeted: false,
  lastTurn: null, cur: null, pendingTyped: null, ora: null, history: [], memory: null,
  start(st) {
    if (this.started) return;
    this.started = true;
    $('app').hidden = false;
    dock.init(); keys.init(); transport.init(); rail.init(); memoryPane.init(); interviewUI.init(); systemPane.init(); advisorPane.init();
    composerEnabled(false);
    this.health = st && st.gpu ? st : null;
    if (this.health) systemPane.render(this.health);
    engine.connect();
  },
};
