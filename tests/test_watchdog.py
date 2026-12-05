"""Watchdog (A2) logic checks — pure functions, no GPU, no server. Run: python tests/test_watchdog.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ora import config  # noqa: E402
from ora.watchdog import MB, describe, detect_ceilings, detect_leaks, slope_per_min  # noqa: E402

FAILS = 0


def ok(cond, msg):
    global FAILS
    print(("  ok   " if cond else "  FAIL ") + msg)
    FAILS += 0 if cond else 1


def series(n, rss=lambda i: 2000 * MB, pid=lambda i: 100, handles=lambda i: 500, gpu=6.0):
    t0 = time.time() - n * 60
    return [{"ts": t0 + i * 60, "worker_pid": pid(i), "worker_rss": rss(i), "worker_vram": 3000 * MB,
             "worker_handles": handles(i), "server_rss": 1200 * MB, "server_handles": 600, "server_threads": 40,
             "gpu_free_gb": gpu} for i in range(n)]


W = config.WATCHDOG_TREND_SAMPLES
print("watchdog")
ok(abs(slope_per_min([(0, 0), (60, 10), (120, 20)]) - 10) < 1e-9, "slope: 10/min on a straight line")
ok(slope_per_min([(0, 5)]) == 0, "slope: one point = 0")
ok(detect_leaks(series(W), W) == [], "flat numbers: no leak")
ok(detect_leaks(series(W - 1, rss=lambda i: (2000 + i * 50) * MB), W) == [], "too few samples: no verdict")
f = detect_leaks(series(W, rss=lambda i: (2000 + i * 40) * MB), W)
ok([x["key"] for x in f] == ["worker_rss"], "steady +40 MB/min over 10 min: worker_rss leak")
ok(f and "climbed 360 MB" in describe(f[0]), "describe: " + (describe(f[0]) if f else "—"))
ok(detect_leaks(series(W, rss=lambda i: (2000 + i * 10) * MB), W) == [], "+10 MB/min (under threshold): no leak")
ok(detect_leaks(series(W, rss=lambda i: (2000 + (400 if i == W - 1 else 0)) * MB), W) == [], "single jump, flat otherwise: no leak")
ok(detect_leaks(series(W, rss=lambda i: (2000 + (i % 2) * 400) * MB), W) == [], "sawtooth (GC-like): no leak")
ok(detect_leaks(series(W, rss=lambda i: (2000 + i * 40) * MB, pid=lambda i: 100 if i < 5 else 200), W) == [],
   "worker restarted inside the window: not a leak")
ok([x["key"] for x in detect_leaks(series(W, handles=lambda i: 500 + i * 30), W)] == ["worker_handles"], "handle leak detected")
s = series(1, rss=lambda i: 7 * 1024 * MB, gpu=0.5)[0]
ok({c["key"] for c in detect_ceilings(s)} == {"worker_rss", "gpu_free_gb"}, "ceilings: 7 GB worker RAM + 0.5 GB GPU free")
ok(detect_ceilings(series(1)[0]) == [], "normal sample: no ceiling")
# A10.5: classic idles at ~8.4 GB — the ceiling follows the engine's own baseline
from ora.watchdog import ceilings_for  # noqa: E402
config.WATCHDOG_WORKER_CEILING_GB = 0.0
ok(ceilings_for(None) == (config.WATCHDOG_WORKER_RSS_GB, config.WATCHDOG_WORKER_VRAM_GB), "no baseline yet: the defaults")
base = {"rss": 8556 * MB, "vram": None}
lim = ceilings_for(base)
ok(lim[0] == 12.5 and lim[1] == config.WATCHDOG_WORKER_VRAM_GB, f"classic baseline 8556 MB → 12.5 GB RAM ceiling ({lim})")
ok(detect_ceilings(series(1, rss=lambda i: 8636 * MB)[0], lim) == [], "classic at 8.43 GB: no ceiling (was recycled at every launch)")
ok([c["key"] for c in detect_ceilings(series(1, rss=lambda i: 13 * 1024 * MB)[0], lim)] == ["worker_rss"], "classic at 13 GB: ceiling")
ok(ceilings_for({"rss": 2900 * MB, "vram": 3000 * MB}) == (6.0, 6.0), "Turbo baseline: the 6 GB floors stay")
config.WATCHDOG_WORKER_CEILING_GB = 9.0
ok(ceilings_for(base)[0] == 9.0, "a set ceiling wins over automatic")
config.WATCHDOG_WORKER_CEILING_GB = 0.0
from ora import settings as _S  # noqa: E402
f = _S.SCHEMA.get("watchdog_voice_gb")
ok(f is not None and f["attr"] == "WATCHDOG_WORKER_CEILING_GB" and f["section"] == "advanced", "Tune › Advanced row exists")
print(f"{'PASS' if not FAILS else 'FAIL'} — {FAILS} failure(s)")
sys.exit(1 if FAILS else 0)
