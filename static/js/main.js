/*
 * ORA Chatterbox v2 — browser UI entry (A5 D4: app.js split into modules, no build step).
 * engine.js is the runtime contract (WebSocket + audio); the modules in static/js/ only react
 * to its events and call its methods. `?demo=1` swaps in static/demo.js (never loaded otherwise).
 * Every module is imported here in the old app.js order; nothing else runs until GO below.
 * The engine handle lives in core.js (a leaf) so module cycles never see it uninitialised.
 */
import '/static/js/util.js';
import '/static/js/core.js';
import '/static/js/stage.js';
import '/static/js/splash.js';
import '/static/js/notify.js';
import '/static/js/bus.js';
import '/static/js/events.js';
import '/static/js/transcript.js';
import '/static/js/clock.js';
import '/static/js/transport.js';
import '/static/js/layout.js';
import '/static/js/keys.js';
import '/static/js/panes/tune.js';
import '/static/js/panes/memory.js';
import '/static/js/panes/system.js';
import '/static/js/panes/advisor.js';
import '/static/js/panes/claude.js';
import '/static/js/panes/audio.js';
import '/static/js/panes/voiceprint.js';
import { DEMO } from '/static/js/util.js';
import { app } from '/static/js/bus.js';
import { demo, engine } from '/static/js/core.js';
import { dock } from '/static/js/layout.js';
import { imageCards, transcript } from '/static/js/transcript.js';
import { memoryPane } from '/static/js/panes/memory.js';
import { rail } from '/static/js/transport.js';
import { sheet } from '/static/js/keys.js';
import { splash } from '/static/js/splash.js';
import { toasts } from '/static/js/notify.js';
imageCards.wire();
if (!DEMO) {                   // interface errors land in logs/app.log (ora.ui) instead of vanishing in the console
  window.addEventListener('error', (e) => engine.log('error', `ui error: ${e.message} @ ${(e.filename || '').split('/').pop()}:${e.lineno}`));
  window.addEventListener('unhandledrejection', (e) => engine.log('error', `ui promise error: ${e.reason && (e.reason.stack || e.reason.message) || e.reason}`.slice(0, 400)));
}

// ============================================================================
// GO
// ============================================================================
transcript.init();
splash.start();
// O4 #29: the second window 'error' handler is gone — every error was logged twice (see the !DEMO block above)
if (DEMO && demo.afterStart) demo.afterStart({ app, dock, sheet, toasts, transcript, rail, memoryPane });

