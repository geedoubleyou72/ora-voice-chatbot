export const $ = (id) => document.getElementById(id);
export const qs = (sel, root = document) => root.querySelector(sel);
export const qsa = (sel, root = document) => Array.from(root.querySelectorAll(sel));
export const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
// A11 work-mode replies: fenced code → <pre>, inline `code`, everything else plain text (escaped)
export function workHtml(text) {
  const out = []; text = String(text || '');
  const re = /```[ \t]*([\w#+.-]*)[ \t]*\n([\s\S]*?)(?:```|$)/g; let at = 0, mm;
  const prose = (t) => { t = t.replace(/^\n+|\n+$/g, ''); if (t) out.push(`<p>${esc(t).replace(/`([^`\n]+)`/g, '<code>$1</code>')}</p>`); };
  while ((mm = re.exec(text)) !== null) {
    prose(text.slice(at, mm.index));
    out.push(`<pre class="code"${mm[1] ? ` data-lang="${esc(mm[1])}"` : ''}><code>${esc(mm[2].replace(/\n$/, ''))}</code></pre>`);
    at = re.lastIndex;
  }
  prose(text.slice(at));
  return out.join('') || '<p></p>';
}
export const icon = (name, cls = 'i s') => `<svg class="${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const fmtMs = (n) => (n == null ? '—' : Math.round(n).toLocaleString('en-US').replace(/,/g, ' '));
export const fmtS = (ms) => (ms == null ? '—' : (ms / 1000).toFixed(ms >= 10000 ? 0 : 1) + ' s');
export const hhmm = (d = new Date()) => d.toTimeString().slice(0, 5);
export const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} },
};

export const params = new URLSearchParams(location.search);
export const DEMO = params.get('demo') === '1';
export function dateLabel(d = new Date()) { return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }); }
// O4 #29: per-id maps that grew for the life of the tab — keep the newest n keys
export function capKeys(obj, n, keep) {
  const ks = Object.keys(obj); if (ks.length <= n) return;
  for (const k of ks.slice(0, ks.length - n)) if (!keep || !keep(k, obj[k])) delete obj[k];
}
export const whenLabel = (iso) => { if (!iso) return ''; const d = new Date(iso); return Number.isNaN(d.getTime()) ? String(iso) : hhmm(d); };
