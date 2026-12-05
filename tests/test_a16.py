"""
A16 headless tests — run with `python tests/test_a16.py`.

C1 clock note (date/time + counted days, on the outgoing message only), C2 a
correction replaces the memory line it contradicts, C3/C4 prompt rules, and
episode lines dated relative to today.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_escalate as TE                             # noqa: E402  (httpx stub, Session fakes)
from ora import clock, config, corrections, memory, profile  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


REAL = ["Born on December 27th, 1980", "Considers September 9th, 1985 as the real birthday",
        "Oldest child Jordan turns 10 on December 2nd", "Riley's birthday is September 9th, born in 1985",
        "Lose 10 pounds by December 27th", "Team offsites are in October and February last year",
        "Drives a 2007 sedan"]


def clock_units():
    print("C1 clock note")
    now = dt.datetime(2026, 10, 13, 19, 31)
    n = clock.note(REAL, now)
    ok(n.startswith("[Right now: Tuesday, October 13, 2026, 7:31 PM.") and n.endswith("]"), f"time line: {n[:60]!r}")
    ok("December 2 (in 50 days): Oldest child Jordan" in n, "Jordan: 50 days")
    ok("December 27 (in 75 days, turns 46): Born on December 27th, 1980" in n, "user: 75 days, turns 46")
    ok("September 9 (in 331 days, turns 42): Riley's" in n, "Riley: 331 days, turns 42")
    ok("Team offsites" not in n and "sedan" not in n, "lines without a month + day left out")
    ok(n.index("December 2 ") < n.index("December 27") < n.index("September 9"), "nearest first")
    ok("days already counted" in n and "Mention the time or a date only if it matters" in n, "told to use the numbers, not to volunteer them")
    d = clock.dated_lines(["Anniversary is Oct 13", "Trip on Oct. 14th", "Party sept 20"], now.date())
    ok([x[1].split(":")[0] for x in d] == ["October 13 (today)", "October 14 (tomorrow)", "September 20 (in 342 days)"],
       f"today / tomorrow / abbreviations: {d}")
    ok(clock.next_date(2, 29, dt.date(2026, 3, 1)) == dt.date(2028, 2, 29), "Feb 29 → next leap year")
    ok(clock.now_text(dt.datetime(2026, 10, 14, 0, 5)) == "Wednesday, October 14, 2026, 12:05 AM", "midnight hour reads 12")
    ok(len(clock.dated_lines([f"Thing on December {i}" for i in range(1, 20)], now.date())) == 6, "capped at 6")
    config.CLOCK_NOTE = False
    ok(clock.note(REAL, now) == "", "switch off → nothing")
    config.CLOCK_NOTE = True
    ok(clock.days_ago("2026-10-08", dt.date(2026, 10, 13)) == "5 days ago" and clock.days_ago("2026-10-12", dt.date(2026, 10, 13)) == "yesterday"
       and clock.days_ago("bad") == "", "episode dates relative")


def correction_units(tmp: Path):
    print("C2 corrections — detection, shortlist, guard, apply")
    yes = ["No, I wasn't. I was born in 1980.", "no I'm not", "Nope, it's Sage", "Actually it's December", "That's not right",
           "That's wrong", "You got that wrong", "I never said that", "Wrong, it's Morgan"]
    no = ["No problem", "No worries, thanks", "Now my birthday is December 27th", "What time is it?", "Know what I mean",
          "nothing much", "No thanks"]
    ok(all(corrections.is_correction(x) for x in yes), f"corrections caught: {[x for x in yes if not corrections.is_correction(x)]}")
    ok(not any(corrections.is_correction(x) for x in no), f"not corrections: {[x for x in no if corrections.is_correction(x)]}")
    said = "September ninth, 1985 is real nice because it's the same day she was born in Sampleville as you were."
    lines = [("Basics", t) for t in REAL] + [("People", "A cousin is 24 and married, living nearby"),
                                              ("Interaction patterns", "Talks to ORA most in the evening (5–10 pm)")]
    sl = corrections.shortlist(said, lines)
    texts = [t for _, t in sl]
    ok(texts[:2] == ["Considers September 9th, 1985 as the real birthday", "Riley's birthday is September 9th, born in 1985"]
       or set(texts[:2]) == {"Considers September 9th, 1985 as the real birthday", "Riley's birthday is September 9th, born in 1985"},
       f"the two September lines lead the shortlist: {texts}")
    ok("Drives a 2007 sedan" not in texts and not any("evening" in t for t in texts), "unrelated + measured lines left out")
    spoken = corrections.shortlist("Riley's birthday is September ninth.", lines)
    ok(any("Riley" in t for _, t in spoken), "spoken ordinals ('ninth') still match '9th'")
    cands = sl[:3]
    r = corrections.parse('{"wrong": [1, 9, 1], "fact": "Born in 1980", "section": "Basics"}', cands, "No, I wasn't. I was born in 1980.")
    ok(r["remove"] == [cands[0]] and r["add"] == ("Basics", "Born in 1980"), f"out-of-range + duplicate ids dropped, fact kept: {r}")
    r = corrections.parse('{"wrong": [], "fact": "Loves sushi", "section": "Basics"}', cands, "No, I wasn't. I was born in 1980.")
    ok(r["add"] is None, "a fact not in his words is dropped")
    r = corrections.parse("garbage", cands, "no")
    ok(r == {"remove": [], "add": None}, "unparsable → nothing changes")
    r = corrections.parse('{"wrong": [1,2,3], "fact": "", "section": ""}', cands, "no")
    ok(len(r["remove"]) == 2, "never more than 2 lines removed")

    path = tmp / "profile.md"
    for t in REAL[:4]:
        profile.add(path, "Basics", t, "interview")
    done = corrections.apply(path, {"remove": [("Basics", "Considers September 9th, 1985 as the real birthday")],
                                    "add": ("Basics", "Born on December 27th, 1980")})
    after = [l.text for _, l in profile.load(path).all()]
    ok("Considers September 9th, 1985 as the real birthday" not in after and "Riley's birthday is September 9th, born in 1985" in after,
       "only the contradicted line removed")
    ok(done["removed"] == [("Basics", "Considers September 9th, 1985 as the real birthday")] and done["added"] is None,
       "the corrected fact already there → not added twice")


async def session_tests(tmp: Path):
    print("through a real Session (fake LLM + fake voice)")
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.A7_ENABLED = False
    config.VISION_ENABLED = False
    config.TALK_MAX_SENTENCES = 2
    memory.ensure_dirs()
    ppath = memory._paths()["profile"]
    for t in REAL[:4]:
        profile.add(ppath, "Basics" if "Jordan" not in t else "People", t, "interview")
    loop = asyncio.get_running_loop()
    e = TE.Engines()
    e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), TE.FakeStt(), TE.ScriptLlm(), TE.FakeHealth(), {}, None
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    await e.tts.wait_ready(30)
    ws = TE.FakeWS()
    s = Session(ws, e, "t"); s.history = []; s._seed_rows = []
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)

    e.llm.push(("text", "It's seven thirty."))
    await TE.run_text(s, "what time is it")
    sent = e.llm.calls[-1]["messages"]
    last = sent[-1]["content"]
    ok(last.startswith("what time is it\n\n[Right now: ") and last.endswith("]") and "December 2 (in " in last,
       f"clock note at the end of the outgoing message: {last[:90]!r}")
    ok(not any("Right now:" in (m.get("content") or "") for m in s.history), "never stored in the history")
    ok("Right now" not in sent[0]["content"], "system prompt has no clock (LM Studio cache keeps hitting)")
    ok(memory.FACT_RULES in sent[0]["content"] and memory.PLAIN_RULES in sent[0]["content"], "fact + plain-English rules in the system prompt")
    sys1 = sent[0]["content"]
    e.llm.push(("text", "Sure."))
    await TE.run_text(s, "ok")
    nxt = e.llm.calls[-1]["messages"]
    ok(nxt[0]["content"] == sys1, "system prompt byte-identical across turns")
    flat = lambda ms: "".join(f"<{m['role']}>{m['content']}" for m in ms)        # noqa: E731
    prev_upto_words = flat(sent[:-1]) + "<user>what time is it"
    ok(flat(nxt).startswith(prev_upto_words), "next prompt repeats the last one up to his words → cache covers all but the note")
    config.TALK_PLAIN = False
    memory._prompt_cache["key"] = None
    e.llm.push(("text", "Sure."))
    await TE.run_text(s, "ok then")
    ok(memory.PLAIN_RULES not in e.llm.calls[-1]["messages"][0]["content"], "plain-English rule switchable")
    config.TALK_PLAIN = True

    # C2: ORA states the wrong line, Grant corrects → the line goes, after ORA has spoken
    e.llm.push(("text", "September ninth, 1985 is the one that counts for both of you."))
    await TE.run_text(s, "tell me about my birthday")
    n_before = len(e.llm.calls)
    e.llm.push(("text", "Got it, December twenty-seventh."))
    e.llm.push(("text", json.dumps({"wrong": [1], "fact": "Born in 1980", "section": "Basics"})))
    t = await TE.run_text(s, "No, I wasn't. I was born in 1980.")
    reply_call = e.llm.calls[n_before]
    ok(reply_call["messages"][-1]["content"].startswith("No, I wasn't. I was born in 1980."), "the reply was generated first")
    ok(await TE.wait_for(lambda: any(m.get("type") == "notice" and "Memory fixed" in m.get("text", "") for m in ws.json), 10),
       "notice: memory fixed")
    judge = e.llm.calls[n_before + 1]["messages"]
    ok("ORA said: September ninth, 1985" in judge[1]["content"] and "1. [Basics] Considers September 9th, 1985" in judge[1]["content"],
       f"judge sees ORA's line, his correction and the shortlist: {judge[1]['content'][:160]!r}")
    after = [l.text for _, l in profile.load(ppath).all()]
    ok("Considers September 9th, 1985 as the real birthday" not in after and "Riley's birthday is September 9th, born in 1985" in after,
       "wrong line gone, Riley's kept")
    ok(any(m.get("type") == "mem" and m.get("why") == "correction" for m in ws.json), "memory panel told to refresh")

    # not a correction / nothing in memory behind it → no extra LLM call
    n = len(e.llm.calls)
    e.llm.push(("text", "Nice."))
    await TE.run_text(s, "I like pizza")
    e.llm.push(("text", "Okay."))
    await TE.run_text(s, "No, the blue one")
    await asyncio.sleep(0.6)
    ok(len(e.llm.calls) == n + 2, f"plain line / correction with no memory behind it → no judge call ({len(e.llm.calls) - n} calls)")
    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


def episodes_dated(tmp: Path):
    print("episodes dated relative to today")
    src = (ROOT / "ora" / "memory.py").read_text(encoding="utf-8")
    ok("clock.days_ago(e[\"date\"])" in src and 'time.strftime("%Y-%m-%d"))' in src, "'(5 days ago)' on each episode line; prompt re-made at midnight")


def main():
    clock_units()
    with tempfile.TemporaryDirectory() as d:
        correction_units(Path(d))
        asyncio.run(session_tests(Path(d)))
        episodes_dated(Path(d))
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
