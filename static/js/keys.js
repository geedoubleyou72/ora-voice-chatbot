import { $, qs } from '/static/js/util.js';
import { dock } from '/static/js/layout.js';
import { toasts } from '/static/js/notify.js';
import { transport } from '/static/js/transport.js';
import { tune } from '/static/js/panes/tune.js';
import { workMode } from '/static/js/transcript.js';
// ============================================================================
// KEYBOARD MAP — single letters ignored while a field has focus
// ============================================================================
export const keys = {
  init() {
    document.addEventListener('keydown', (e) => {
      const ae = document.activeElement; const inField = ae && (/INPUT|TEXTAREA|SELECT/.test(ae.tagName) || ae.isContentEditable);
      if (qs('dialog[open]')) return;   // a modal (confirm, enrollment) owns the keys; Esc closes it natively
      if (e.key === 'Escape') {
        e.preventDefault();
        if ($('shortcuts').classList.contains('on')) return sheet(false);
        const pop = qs('.pop.on'); if (pop) return tune.closePop();
        if (toasts.isOpen()) return toasts.open(false);
        if (inField && ae.id !== 'composer') { ae.blur(); return; }
        transport.stop(); return;   // Esc stops speech; notices stay until their X
      }
      if ((e.ctrlKey || e.metaKey) && e.key === '\\') { e.preventDefault(); dock.collapse(!dock.collapsed); return; }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') { e.preventDefault(); dock.switch('tune'); $('filter').focus(); $('filter').select(); return; }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === '?' && !inField) { e.preventDefault(); sheet(!$('shortcuts').classList.contains('on')); return; }
      if (inField) return;
      if (e.key === ' ') { if (ae && ae.tagName === 'BUTTON') return; e.preventDefault(); if (!e.repeat) transport.pttDown(); return; }
      const k = e.key.toLowerCase();
      if (k === 'l') { e.preventDefault(); transport.toggleMic(); }
      else if (k === 'n') { e.preventDefault(); transport.reset(); }
      else if (k === 'w') { e.preventDefault(); workMode.toggle(); }
      else if (k === 't' || k === 'm' || k === 's' || k === 'a') dock.tabClick({ t: 'tune', m: 'memory', s: 'system', a: 'advisor' }[k]);
      else if (k === 'f') { e.preventDefault(); dock.toggleView(); }
      else if (e.key === ']') { e.preventDefault(); dock.collapse(!dock.collapsed); }
      else if (e.key === '[') { e.preventDefault(); dock.toggleLeft(); }
      else if (k === 'r') { const b = retryButton(); if (b) { e.preventDefault(); b.click(); } }   // D2: R retries the open panel's error (step 4 gives the ask card first claim)
      else if (k === 'b') { e.preventDefault(); toasts.open(!toasts.isOpen()); }
      else if (k === '/') { e.preventDefault(); $('composer').focus(); }
    });
    document.addEventListener('keyup', (e) => { if (e.key === ' ') transport.pttUp(); });
    window.addEventListener('blur', () => transport.pttUp());
    $('help').onclick = () => sheet(true); $('sc-x').onclick = () => sheet(false);
    $('shortcuts').addEventListener('click', (e) => { if (e.target === $('shortcuts')) sheet(false); });
  },
};
// the retry action of an error block in the open dock panel (D2 §7 keyboard state)
export function retryButton() { const b = qs('#dock .pane.on .state.err [data-retry]:not([disabled])'); return b && b.offsetParent ? b : null; }
export function sheet(on) { $('shortcuts').classList.toggle('on', on); if (on) $('sc-x').focus(); else $('help').focus(); }
