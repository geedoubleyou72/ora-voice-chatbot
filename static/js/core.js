import { DEMO, params } from '/static/js/util.js';
import { OraEngine } from '/static/engine.js';
// ============================================================================
// engine + status source (real, or the scripted demo)
// ============================================================================
export let inputMeter = null;
export let engine, fetchStatus, demo = null;
if (DEMO) {
  demo = await import('/static/demo.js');
  ({ engine, fetchStatus } = demo.createDemo(params));
} else {
  engine = new OraEngine();
  fetchStatus = () => fetch('/api/status', { cache: 'no-store' }).then((r) => r.json());
}
window.ora = engine;
export function setInputMeter(v) { inputMeter = v; }
