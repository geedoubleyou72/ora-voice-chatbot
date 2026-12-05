import { esc, icon } from '/static/js/util.js';
// ============================================================================
// STATE BLOCKS — D2 §5 "State block" + §7 four states per screen (A5 D4 step 3).
// One builder, so every panel's empty / loading / error reads the same:
//   empty   dashed card · title · one-line why · one obvious next action
//   loading solid card · title + count · progress · checklist or a meta line (never a bare spinner)
//   err     solid err border · icon + title · why · cause (mono) · retry path (R)
// Actions: [{ id, label, icon, primary, kbd, retry }]. `retry: true` marks the button the
// panel-wide R key presses (keys.js). Wiring stays with the caller (ids are its own).
// ============================================================================
const CHECK = { done: ['check', 'ok'], live: ['dot', 'live'], todo: ['dot', 'todo'], fail: ['x', 'fail'] };

export function stateBlock({ kind = 'empty', title = '', why = '', cause = '', count = '', prog = null, checks = null, acts = [], id = '', note = '' }) {
  const head = kind === 'loading'
    ? `<div class="st-top"><b class="st-t">${esc(title)}</b>${count ? `<span class="st-n num">${esc(count)}</span>` : ''}</div>`
    : `<h4>${kind === 'err' ? icon('circle-alert', 'i') : ''}${esc(title)}</h4>`;
  const bar = prog != null ? `<div class="prog" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(prog)}"><i style="width:${Math.max(0, Math.min(100, prog)).toFixed(1)}%"></i></div>` : '';
  const list = checks && checks.length ? `<ul class="checks">${checks.map((c) => {
    const [ic, cls] = CHECK[c.state] || CHECK.todo;
    return `<li class="${cls}"><span class="ck">${ic === 'dot' ? '<i></i>' : icon(ic)}</span><span class="cl">${esc(c.label)}</span><span class="cd">${esc(c.detail || '')}</span><span class="cn num">${esc(c.num ?? '')}</span></li>`;
  }).join('')}</ul>` : '';
  const btns = acts.length ? `<div class="acts">${acts.map((a) => `<button class="btn sm${a.primary ? ' primary' : a.ghost ? ' ghost' : ''}" id="${esc(a.id)}"${a.retry ? ' data-retry' : ''}>${a.icon ? icon(a.icon) : ''}${esc(a.label)}${a.kbd ? `<kbd>${esc(a.kbd)}</kbd>` : ''}</button>`).join('')}</div>` : '';
  const body = kind === 'loading'
    ? head + bar + list + (why ? `<p class="meta">${esc(why)}</p>` : '')
    : head + (why ? `<p>${esc(why)}</p>` : '') + list + (cause ? `<code class="cause">${esc(cause)}</code>` : '') + btns + (note ? `<p class="meta">${esc(note)}</p>` : '');
  const role = kind === 'err' ? ' role="alert"' : kind === 'loading' ? ' role="status" aria-live="polite"' : '';
  return `<div class="state ${kind}"${id ? ` id="${esc(id)}"` : ''}${role}>${body}${kind === 'loading' ? btns : ''}</div>`;
}

// skeleton cards (D2 Memory/System loading): n cards of 3 shimmer lines
export function skelCards(n = 3) {
  return Array.from({ length: n }, () => '<div class="group sk-card" aria-hidden="true"><div class="sk" style="width:34%"></div><div class="sk"></div><div class="sk" style="width:72%"></div><div class="sk" style="width:80%"></div></div>').join('');
}

// wire a block's buttons by id → handler; ignores ids not in the block
export function wire(map) { for (const [id, fn] of Object.entries(map)) { const b = document.getElementById(id); if (b) b.onclick = fn; } }

// put a block into its slot; same html → no-op, same kind → swap without replaying the entrance (5 s health ticks)
export function put(box, html) {
  if (!box || box.dataset.h === html) return false;
  const was = box.firstElementChild && box.firstElementChild.className.replace(' still', '');
  box.innerHTML = html; box.dataset.h = html;
  const now = box.firstElementChild; if (now && was && now.className === was) now.classList.add('still');
  return true;
}
