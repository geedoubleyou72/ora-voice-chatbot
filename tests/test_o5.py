"""
A4 O5 — frontend render cost + websocket chatter.   python tests/test_o5.py

Server part runs anywhere. Browser part needs Playwright + Chromium (the cloud test
bench has both); it serves the project folder and drives ?demo=1, skipped otherwise.
"""
from __future__ import annotations

import asyncio
import functools
import http.server
import socketserver
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


# ------------------------------------------------------------------ server ---
def t_meter_chatter():
    print("VAD meter messages")
    import test_claude as TC  # noqa: F401  (httpx stub when httpx is missing)
    from ora import session as S
    s = S.Session.__new__(S.Session)
    sent = []
    s._level_last_sent = 0.0
    s._fire = lambda coro: (coro.close(), None)[1]
    s.send_json = lambda obj: (sent.append(obj), _noop())[1]
    t = [1000.0]
    real = S.time.time
    S.time.time = lambda: t[0]
    try:
        for i in range(125):                 # 10 s of silence at the VAD's ~12.5 reports/s
            t[0] += 0.08
            s._on_level(0.001, 0.0002)
        quiet = len(sent)
        ok(quiet <= 12, f"10 s of silence → {quiet} meter messages (was 125)")
        sent.clear()
        for i in range(25):                  # 2 s of speech, VAD moving
            t[0] += 0.08
            s._on_level(0.2 + 0.6 * ((i % 5) / 4), 0.05)
        ok(len(sent) >= 20, f"speech still streams the meter ({len(sent)} of 25)")
        ok(all(set(m) == {"type", "vad"} for m in sent), "payload is just {type, vad} — unused rms dropped")
        ok(all(m["vad"] == round(m["vad"], 2) for m in sent), "vad rounded to 0.01")
    finally:
        S.time.time = real


async def _noop_coro():
    return None


def _noop():
    return _noop_coro()


# ----------------------------------------------------------------- browser ---
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def _serve():
    h = functools.partial(_Quiet, directory=str(ROOT))
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), h)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/static/index.html?demo=1"


async def t_browser(base):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        errs = []

        async def page(q=""):
            pg = await b.new_page(viewport={"width": 1920, "height": 1080})
            pg.on("pageerror", lambda e: errs.append(str(e)))
            await pg.goto(base + q)
            return pg

        print("transcript streaming")
        pg = await page()
        cdp = await pg.context.new_cdp_session(pg)
        await cdp.send("Performance.enable")
        m0 = {m["name"]: m["value"] for m in (await cdp.send("Performance.getMetrics"))["metrics"]}
        await asyncio.sleep(9.5)            # the demo replays its conversation word by word
        m1 = {m["name"]: m["value"] for m in (await cdp.send("Performance.getMetrics"))["metrics"]}
        lay = m1["LayoutCount"] - m0["LayoutCount"]
        ok(lay < 400, f"replay: {lay:.0f} layouts (was 767 — one forced layout per token)")
        r = await pg.evaluate("""() => { const ps = [...document.querySelectorAll('#transcript .turn-ora .body p')];
            return { n: ps.length, multi: ps.filter(p => p.childNodes.length > 1).length,
                     text: ps.map(p => p.textContent).join('|').length }; }""")
        ok(r["n"] >= 2 and r["text"] > 40, f"ORA replies rendered ({r['n']} turns)")
        ok(r["multi"] == 0, "each reply is one text node (appendData, not textContent +=)")
        # a token stream into a live turn: text identical to the concatenation
        txt = await pg.evaluate("""async () => { const t = window.ora; const id = 99001;
            const words = ['Hello', ' there,', ' this', ' is', ' a', ' streamed', ' reply.'];
            for (const w of words) t.emit('token', { type: 'token', turn: id, text: w });
            await new Promise(r => setTimeout(r, 900));   // transcript scrolls smoothly
            const el = document.querySelector('.turn-ora[data-turn="99001"] .body p');
            const sc = document.getElementById('transcript');
            return { text: el && el.textContent, nodes: el && el.childNodes.length,
                     bottom: sc.scrollHeight - sc.scrollTop - sc.clientHeight }; }""")
        ok(txt["text"] == "Hello there, this is a streamed reply." and txt["nodes"] == 1, f"streamed text intact: {txt['text']!r}")
        ok(txt["bottom"] <= 2, f"still scrolled to the newest line (gap {txt['bottom']} px)")
        await pg.close()

        print("System pane")
        pg = await page()                   # Talk view, Tune open
        await asyncio.sleep(3)
        n = await pg.evaluate("""() => new Promise(res => { let n = 0; const kv = document.getElementById('sys-kv');
            const mo = new MutationObserver(ms => n += ms.length); mo.observe(kv, { subtree: true, childList: true, attributes: true, characterData: true });
            for (let i = 0; i < 4; i++) window.ora.emit('health', { ...(window.ora.health || {}), type: 'health', ready: true, gpu: { ok: true, name: 'RTX 5080', total_gb: 16, free_gb: 6 + i / 10, used_gb: 10 - i / 10 } });
            setTimeout(() => { mo.disconnect(); res(n); }, 300); })""")
        ok(n == 0, f"hidden System pane not rebuilt by health ({n} mutations, was 4 rebuilds)")
        await pg.keyboard.press("s")        # S opens System
        await asyncio.sleep(0.5)
        shown = await pg.evaluate("() => document.getElementById('sys-kv').textContent")
        ok("RTX 5080" in shown and "6.3" in shown, "opening System shows the latest health right away")
        n2 = await pg.evaluate("""() => new Promise(res => { const kv = document.getElementById('sys-kv');
            const H = { type: 'health', ready: true, boot_s: 12, gpu: { ok: true, name: 'RTX 5080', total_gb: 16, free_gb: 7, used_gb: 9 }, tts: { ready: true, alive: true, engine: 'turbo', error: 'boom' } };
            window.ora.emit('health', H);
            const btn = kv.querySelector('[data-detail]'); if (btn) btn.click();
            let n = 0; const mo = new MutationObserver(ms => n += ms.length); mo.observe(kv, { subtree: true, childList: true });
            window.ora.emit('health', { ...H }); window.ora.emit('health', { ...H });
            setTimeout(() => { mo.disconnect(); const d = kv.querySelector('.detail'); res({ n, open: !!(d && d.classList.contains('on')) }); }, 300); })""")
        ok(n2["n"] == 0, f"visible + unchanged health → no rebuild ({n2['n']})")
        ok(n2["open"], "an open 'Show details' stays open across health updates")
        await pg.close()

        print("Tune › Audio level meter")
        pg = await page()                   # Tune is the open pane; the meter row is below the fold
        await asyncio.sleep(10)
        n = await pg.evaluate("""() => new Promise(res => { let n = 0; const el = document.getElementById('au-lvl');
            const mo = new MutationObserver(ms => n += ms.length); mo.observe(el, { subtree: true, attributes: true });
            setTimeout(() => { mo.disconnect(); res(n); }, 3000); })""")
        ok(n == 0, f"meter row out of view → no style writes ({n} in 3 s, was ~120)")
        r = await pg.evaluate("""() => new Promise(res => { const el = document.getElementById('au-mtr'); el.scrollIntoView({ block: 'center' });
            let n = 0; const mo = new MutationObserver(ms => n += ms.length); mo.observe(document.getElementById('au-lvl'), { subtree: true, attributes: true });
            setTimeout(() => { mo.disconnect(); res(n); }, 3000); })""")
        ok(r > 20, f"scrolled into view → it moves again ({r} updates in 3 s)")
        await pg.keyboard.press("m")        # another pane
        await asyncio.sleep(0.5)
        n = await pg.evaluate("""() => new Promise(res => { let n = 0; const mo = new MutationObserver(ms => n += ms.length);
            mo.observe(document.getElementById('au-lvl'), { subtree: true, attributes: true });
            setTimeout(() => { mo.disconnect(); res(n); }, 2000); })""")
        ok(n <= 3, f"Memory open instead → meter idle ({n})")
        await pg.close()

        print("engine")
        pg = await page()
        r = await pg.evaluate("""async () => { const { OraEngine } = await import('/static/engine.js'); const e = new OraEngine();
            const got = []; e.on('notice', (m) => got.push(m));
            let threw = false; try { e._onMessage({ data: '{not json' }); } catch (x) { threw = true; }
            e._onMessage({ data: JSON.stringify({ type: 'notice', level: 'info', text: 'hi' }) });
            return { threw, bad: e.badFrames, got: got.length }; }""")
        ok(not r["threw"] and r["bad"] == 1, "malformed frame counted, not thrown")
        ok(r["got"] == 1, "next frame still handled")
        await pg.close()

        print("demo scenes")
        for sc in ("", "&scene=claude", "&scene=memsearch", "&scene=painting", "&scene=work"):
            pg = await page(sc)
            await asyncio.sleep(9.5)
            await pg.close()
        ok(not errs, f"0 page errors across scenes ({errs[:2]})")
        await b.close()


if __name__ == "__main__":
    t_meter_chatter()
    try:
        import playwright  # noqa: F401
        have = True
    except ImportError:
        have = False
        print("browser checks skipped (no Playwright)")
    if have:
        srv, base = _serve()
        try:
            asyncio.run(t_browser(base))
        finally:
            srv.shutdown()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
