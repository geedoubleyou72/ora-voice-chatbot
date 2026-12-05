"""A10.2b first-run interview — run with `python tests/test_interview.py`.
Covers: the question bank, the spoken controls (skip / go back / repeat /
later / continue the interview), the two-phase answer → commit flow incl.
Grant talking over ORA, local-model follow-ups (good, bad, slow), section
bridges, distill into profile.md (grounding, fallback, redo keeps other
lines, a voice reply pausing the distill), pause → restart → resume, the
end, and the session end to end with the fake voice engine (greet replaces
the greeting, typed answers, archive + seed rules, hello payload). Temp dirs
and fakes only — never touches memory/."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("httpx", types.ModuleType("httpx"))

from ora import config, interview as I, memdb, profile as P  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    PASS += bool(cond); FAIL += (not cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")


class FakeLlm:
    """stream_chat answers from a queue of replies (str, Exception, or ("slow", s))."""
    def __init__(self, replies=None, default=""):
        self.replies, self.default, self.calls, self.msgs = list(replies or []), default, 0, []

    def model(self): return "fake-9b"

    async def stream_chat(self, messages, *, max_tokens=None, temperature=None):
        self.calls += 1
        self.msgs.append(messages)
        r = self.replies.pop(0) if self.replies else self.default
        if isinstance(r, tuple) and r[0] == "slow":
            await asyncio.sleep(r[1]); r = r[2]
        if isinstance(r, Exception):
            raise r
        for i in range(0, len(r), 7):
            await asyncio.sleep(0)
            yield r[i:i + 7]


def fu(ack="", q=""):
    return json.dumps({"ack": ack, "follow_up": q})


def make(tmp: Path, llm=None, bank=None):
    db = memdb.MemDB(tmp / "ora.db")
    prof = tmp / "profile.md"
    logged = []
    iv = I.Interview(lambda: db, llm, profile_path_fn=lambda: prof, bank=bank,
                     log_fn=lambda *a: logged.append(a))
    return iv, db, prof, logged


SMALL = {"sections": [
    {"id": "basics", "name": "Basics", "title": "The basics", "intro": "First, the basics.", "questions": [
        {"id": "b1", "key": "Name to use", "q": "What should I call you?"},
        {"id": "b2", "key": "Home", "q": "Where do you live?", "f": True},
        {"id": "b3", "key": "Grew up", "q": "Where did you grow up?"}]},
    {"id": "talk", "name": "How to talk to me", "title": "How I should talk to you", "intro": "Last part.", "questions": [
        {"id": "c1", "key": "Answer length", "q": "Short or detailed?"},
        {"id": "c2", "key": "Humour", "q": "How much humour?"}]}]}


# ===================================================================== bank
def t_bank():
    print("question bank")
    b = I.load_bank()
    ok(len(b.sections) == 10, f"10 sections ({len(b.sections)})")
    ok(80 <= len(b.order) <= 100, f"~90 questions ({len(b.order)})")
    ok(all(s.name in P.SECTIONS and s.name != P.PATTERNS for s in b.sections), "every section maps to a profile.md section")
    ok({s.name for s in b.sections} == set(P.LEARNABLE), "all ten learnable profile sections are covered")
    ok(all(q.text.endswith("?") or q.text.endswith(".") for q in b.order), "questions are full sentences")
    ok(all(s.intro for s in b.sections), "every section has a spoken intro")
    try:
        I.Bank({"sections": [{"id": "x", "questions": [{"id": "a", "q": "A?"}, {"id": "a", "q": "B?"}]}]})
        ok(False, "duplicate ids rejected")
    except ValueError:
        ok(True, "duplicate ids rejected")


# ================================================================ controls
def t_controls():
    print("spoken controls")
    pause = ["Let's continue later.", "can we finish this later", "pause the interview", "Stop the interview please",
             "that's enough for now", "Not now.", "let's pick this up tomorrow"]
    no_pause = ["Later this year I want to open the shop.", "I finish work later on Fridays",
                "Not now, but I used to run every morning before work and I want to again"]
    ok(all(I.PAUSE.search(x) for x in pause), "pause phrases caught")
    ok(not any(I.PAUSE.search(x) and len(x.split()) <= 10 for x in no_pause), "real answers mentioning 'later' are not a pause")
    ok(all(I.SKIP.match(x) for x in ["Skip.", "skip that one", "Pass", "next question", "I'd rather not say", "move on", "ORA, skip"]),
       "skip phrases caught")
    ok(not any(I.SKIP.match(x) for x in ["I skip breakfast most days", "Next year I want a lathe", "pass the time building things"]),
       "answers containing skip/next/pass are answers")
    ok(all(I.BACK.match(x) for x in ["go back", "Wait, go back one.", "previous question", "change my answer"]), "go back caught")
    ok(not I.BACK.match("I want to go back to school"), "'go back to school' is an answer")
    ok(all(I.REPEAT.match(x) for x in ["repeat that", "Say that again?", "what was the question", "Sorry?", "Pardon?"]),
       "repeat caught")
    ok(not I.REPEAT.match("Sorry, I grew up in Plano"), "an answer starting with sorry is an answer")
    ok(all(I.RESUME.search(x) for x in ["let's continue the interview", "Resume the interview", "start the personal interview",
                                         "can we get back to the interview"]), "resume phrases caught")


# ===================================================================== flow
async def t_flow(tmp: Path):
    print("answer → commit flow")
    config.INTERVIEW_FOLLOWUPS = True
    llm = FakeLlm([fu("Exampletown, nice and quiet.", "What do you like most about living out there?")])
    iv, db, prof, logged = make(tmp, llm, I.Bank(SMALL))
    ok(iv.available() and iv.due(), "fresh store → interview due")
    ok(iv.status()["state"] == "new" and iv.status()["current"]["qid"] == "b1", "status: new, first question b1")
    p = iv.start()
    ok(p.kind == "start" and p.say.startswith(I.INTRO[:30]) and p.say.endswith("What should I call you?"),
       "first start: intro + section intro + q1")
    iv.commit(p)
    ok(iv.active and iv.cur == "b1" and db.interview_rows()["b1"]["status"] == "asked", "commit → b1 asked")
    ok(db.kv_get("interview.started"), "start time recorded")

    p = await iv.answer("Grant is fine.")
    ok(p.kind == "answer" and p.answered and p.next_qid == "b2" and p.say.endswith("Where do you live?"), f"b1 answered → b2 ({p.say!r})")
    ok(llm.calls == 0, "no follow-up call for a question without 'f'")
    ok(iv.cur == "b1", "cursor only moves on commit")
    iv.commit(p)

    p = await iv.answer("Exampletown near Sampleville, about six years now.")
    ok(p.kind == "followup" and p.follow and p.say.startswith("Exampletown, nice and quiet."), f"follow-up asked ({p.say!r})")
    ok(llm.calls == 1 and "Exampletown near Sampleville" in llm.msgs[-1][1]["content"], "follow-up prompt carries his answer")
    iv.commit(p)
    ok(iv.follow and iv.cur == "b2", "follow-up state")
    st = iv.status()
    ok(st["current"]["question"] == p.follow, "status shows the follow-up as the current question")
    p = await iv.answer("The quiet and the space for my shop.")
    ok(p.kind == "answer" and p.next_qid == "b3", "follow-up answered → b3 (never two follow-ups)")
    ok(llm.calls == 1, "no LLM call for a follow-up answer")
    rows = db.interview_rows()
    ok(rows["b2+f"]["answer"] == "The quiet and the space for my shop." and rows["b2+f"]["question"] == iv.follow,
       "follow-up stored verbatim with its question")
    iv.commit(p)

    # Grant keeps talking before ORA's reply goes out → same answer, extended
    p1 = await iv.answer("I grew up in")
    p2 = await iv.answer("Garland, Texas, mostly.")
    ok(db.interview_rows()["b3"]["answer"] == "I grew up in Garland, Texas, mostly.", "uncommitted reply → next words extend the answer")
    ok(p2.finished == ["basics"] and "That's the basics done — 1 part to go." in p2.say and "Last part." in p2.say
       and p2.say.endswith("Short or detailed?"), f"section bridge ({p2.say!r})")
    iv.commit(p2)
    await iv.drain()
    text = prof.read_text(encoding="utf-8")
    ok("## Basics" in text and "· interview›" in text, "basics distilled into profile.md with an interview tag")
    ok(db.kv_get("interview.distilled.basics"), "distill recorded")
    ok(logged and logged[0][2] == "interview", "profile_log rows written")

    # repeat / go back / skip
    p = await iv.answer("say that again")
    ok(p.kind == "repeat" and p.say == "Short or detailed?", "repeat says the question again")
    iv.commit(p)
    p = await iv.answer("go back")
    ok(p.kind == "back" and p.next_qid == "b3" and "You said: I grew up in Garland, Texas, mostly." in p.say, f"go back re-asks b3 ({p.say!r})")
    iv.commit(p)
    ok(db.interview_rows()["b3"]["status"] == "asked", "b3 open again")
    p = await iv.answer("Garland. Then Plano for high school.")
    ok(p.next_qid == "c1" and db.interview_rows()["b3"]["answer"] == "Garland. Then Plano for high school.",
       "new answer replaces the old one, back to where we were")
    iv.commit(p)
    p = await iv.answer("Skip.")
    ok(p.kind == "skip" and p.next_qid == "c2" and db.interview_rows()["c1"]["status"] == "skipped", "skip → c1 skipped, c2 next")
    iv.commit(p)
    ok(I.SKIP.match("Skip.") and not p.answered, "a skip is not logged as an answer")

    # pause → a new process resumes at c2
    p = await iv.answer("Let's continue later.")
    ok(p.pause and "1 question to go" in p.say, f"pause line ({p.say!r})")
    iv.commit(p)
    ok(not iv.active and db.kv_get("interview.paused") and iv.due(), "paused, still due next launch")
    iv2 = I.Interview(lambda: db, FakeLlm(), profile_path_fn=lambda: prof, bank=I.Bank(SMALL))
    ok(iv2.status()["state"] == "paused", "restart: state paused")
    p = iv2.start()
    ok(p.kind == "resume" and "how i should talk to you, 1 question to go" in p.say.lower() and p.say.endswith("How much humour?"),
       f"resume line ({p.say!r})")
    iv2.commit(p)
    p = await iv2.answer("Dry humour, not much.")
    ok(p.done and p.say.endswith(I.OUTRO) and p.finished == ["talk"], "last answer → outro")
    iv2.commit(p)
    await iv2.drain()
    ok(not iv2.active and iv2.completed() and not iv2.due(), "complete → not due any more")
    ok(iv2.status()["state"] == "done" and iv2.status()["done"] == 5, "status: done, 5 of 5")
    prof_text = prof.read_text(encoding="utf-8")
    ok("## How to talk to me" in prof_text, "talk section distilled")

    # redo a section → due again, its lines replaced, other lines kept
    P.add(prof, "Basics", "Has a dog named Rio", "chat 2026-10-01")
    ok(iv2.redo("basics") and iv2.due() and not iv2.completed(), "redo basics → due again")
    ok("b1" not in db.interview_rows() and "c2" in db.interview_rows(), "only basics reopened")
    p = iv2.start()
    ok(p.next_qid == "b1" and p.kind == "resume", "redo starts at b1")
    db.close()


async def t_followup_edges(tmp: Path):
    print("follow-up edge cases")
    config.INTERVIEW_FOLLOWUP_TIMEOUT_S = 0.2
    cases = [
        (RuntimeError("LM Studio down"), "error → scripted question"),
        (("slow", 1.0, fu("ok", "Why?")), "slow model → scripted question"),
        ("not json at all", "garbage → scripted question"),
        (fu("Nice.", "What colour is it"), "follow-up without a question mark dropped"),
        (fu("Nice.", "Where do you live?"), "follow-up repeating the question dropped"),
    ]
    for i, (reply, name) in enumerate(cases):
        iv, db, *_ = make(tmp / f"f{i}", FakeLlm([reply]), I.Bank(SMALL))
        iv.commit(iv.start()); iv.commit(await iv.answer("Grant."))
        t0 = time.perf_counter()
        p = await iv.answer("Exampletown near Sampleville for six years.")
        ok(p.kind == "answer" and p.next_qid == "b3" and p.say.endswith("Where did you grow up?"),
           f"{name} ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        db.close()
    iv, db, *_ = make(tmp / "short", FakeLlm([fu("x", "y?")]), I.Bank(SMALL))
    iv.commit(iv.start()); iv.commit(await iv.answer("Grant."))
    p = await iv.answer("Texas.")
    ok(iv.llm.calls == 0 and p.next_qid == "b3", "one-word answer → no follow-up call")
    db.close()
    config.INTERVIEW_FOLLOWUPS = False
    iv, db, *_ = make(tmp / "off", FakeLlm([fu("x", "y?")]), I.Bank(SMALL))
    iv.commit(iv.start()); iv.commit(await iv.answer("Grant."))
    await iv.answer("Exampletown near Sampleville for six years.")
    ok(iv.llm.calls == 0, "INTERVIEW_FOLLOWUPS off → no call")
    config.INTERVIEW_FOLLOWUPS = True
    config.INTERVIEW_FOLLOWUP_TIMEOUT_S = 6.0
    db.close()


async def t_distill(tmp: Path):
    print("distill → profile.md")
    lines = json.dumps({"lines": ["Lives in Exampletown near Sampleville", "Has lived there about six years",
                                  "Enjoys skydiving on weekends", "Goes by Grant"]})
    iv, db, prof, _ = make(tmp, FakeLlm([lines]), I.Bank(SMALL))
    P.add(prof, "Basics", "Has a dog named Rio", "chat 2026-10-01")
    for sid, q, a in [("basics", "b1", "Grant is fine."), ("basics", "b2", "Exampletown near Sampleville, about six years now.")]:
        db.interview_set(q, sid, "?", "answered", a)
    n = await iv.distill("basics")
    pr = P.load(prof)
    texts = [l.text for l in pr.lines("Basics")]
    ok("Lives in Exampletown near Sampleville" in texts and "Goes by Grant" in texts, f"grounded lines written ({texts})")
    ok("Enjoys skydiving on weekends" not in texts, "ungrounded line dropped")
    ok("Has a dog named Rio" in texts, "lines from elsewhere kept")
    ok(all(l.source == "interview" for l in pr.lines("Basics") if l.text != "Has a dog named Rio"), "tagged interview")
    sys_msg = iv.llm.msgs[-1][0]["content"]
    ok("Basics" in sys_msg and "ONLY a JSON" in sys_msg, "distill prompt names the section")
    # redo with the model down → fallback key: answer lines replace the old interview lines only
    iv.llm = FakeLlm([RuntimeError("down")])
    db.interview_set("b2", "basics", "?", "answered", "Plano now, moved in March.")
    await iv.distill("basics")
    texts = [l.text for l in P.load(prof).lines("Basics")]
    ok("Home: Plano now, moved in March" in texts and "Name to use: Grant is fine" in texts, f"fallback lines ({texts})")
    ok("Lives in Exampletown near Sampleville" not in texts and "Has a dog named Rio" in texts,
       "old interview lines replaced, others kept")
    # talk section gets the rule-style prompt
    iv.llm = FakeLlm([json.dumps({"lines": ["Keep answers short unless he asks for detail"]})])
    db.interview_set("c1", "talk", "Short or detailed?", "answered", "Short, unless I ask for detail.")
    await iv.distill("talk")
    ok("rule for ORA" in iv.llm.msgs[-1][0]["content"], "talk section asks for rules")
    ok("Keep answers short unless he asks for detail" in [l.text for l in P.load(prof).lines("How to talk to me")],
       "talk rule written")
    ok(set(iv.dirty_sections()) == set(), "nothing dirty after distill")
    db.interview_set("c2", "talk", "How much humour?", "answered", "Dry, a little.")
    ok(iv.dirty_sections() == ["talk"], "a newer answer makes the section dirty again")

    # a voice reply needs the model → distill cancelled, re-queued, finishes later
    iv.llm = FakeLlm([("slow", 0.5, json.dumps({"lines": ["Likes dry humour"]})),
                      json.dumps({"lines": ["Likes dry humour, a little"]})])
    iv.queue_distill("talk")
    await asyncio.sleep(0.05)
    ok(iv.distilling == "talk", "distill running")
    iv.hold()
    await asyncio.sleep(0.05)
    ok("talk" in iv._pending and iv.distilling is None, "held → re-queued")
    await iv.drain()
    ok(not iv.dirty_sections() and iv.llm.calls == 2, "re-run finished after the hold")
    db.close()


async def t_controls_ui(tmp: Path):
    print("Memory tab controls")
    iv, db, prof, _ = make(tmp, FakeLlm(), I.Bank(SMALL))
    iv.commit(iv.start())
    iv.stop()
    ok(not iv.active and iv.due(), "pause from the tab → still due")
    iv.stop(for_good=True)
    ok(iv.completed() and not iv.due(), "end for good → not due")
    ok(iv.redo("How I should talk to you") and iv.due(), "redo by title")
    ok(not iv.redo("nonsense"), "unknown section → False")
    iv_none = I.Interview(lambda: None, None, profile_path_fn=lambda: prof, bank=I.Bank(SMALL))
    ok(not iv_none.due() and iv_none.status() == {"available": False, "state": "off"}, "no archive → off, never due")
    config.INTERVIEW_ENABLED = False
    ok(not iv.due(), "INTERVIEW_ENABLED off → not due")
    config.INTERVIEW_ENABLED = True
    db.close()


# ================================================================== session
class Eng:
    pass


class FakeWS:
    def __init__(self): self.json, self.bin = [], []
    async def send_text(self, s): self.json.append(json.loads(s))
    async def send_bytes(self, b): self.bin.append(b)
    def of(self, t): return [m for m in self.json if m["type"] == t]


class FakeStt:
    model_name, device, compute = "fake", "cpu", "int8"
    async def transcribe(self, audio): return "hi"
    async def run(self, fn, *a): return fn(*a)


class FakeHealth:
    listeners = set()
    def payload(self): return {"ready": True}
    def gpu_snapshot(self): return {"ok": True, "free_gb": 8.0}


class FakeSilero:
    def load(self): pass
    def reset(self): pass
    def prob(self, frame): return 0.0


async def _until(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return False


async def _turn_done(s, timeout=20.0):
    await asyncio.sleep(0.02)
    if s.turn is not None and s.turn.task is not None:
        await asyncio.wait_for(s.turn.task, timeout)


async def t_session(tmp: Path):
    print("session end to end (fake voice engine)")
    from ora import memory as M
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.A7_ENABLED = False
    config.IMAGE_ENABLED = False
    config.GREETING_TEXT = "Hello Grant."
    M.ensure_dirs()
    db = memdb.MemDB(Path(config.MEMORY_DIR) / "ora.db")
    M._archive["db"] = db
    loop = asyncio.get_running_loop()
    e = Eng()
    e.vad, e.stt, e.health, e.sessions = FakeSilero(), FakeStt(), FakeHealth(), {}
    e.llm = FakeLlm(default=fu("Exampletown, got it.", "What do you like most about it out there?"))
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    e.interview = I.Interview(M.archive_db, e.llm, profile_path_fn=M.profile_path, log_fn=M._profile_log)
    pushed = []
    e.interview.on_change = lambda: pushed.append(1)
    ws = FakeWS()
    s = Session(ws, e, "t")
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    await s.hello()
    ok(ws.of("hello")[-1]["interview"]["state"] == "new", "hello carries interview status (new)")
    ok(s.interview_due(), "due on first launch")
    await s.set_mic(True)

    await s.greet()
    await _turn_done(s)
    reply = ws.of("reply")[-1]["text"]
    ok(reply.startswith(I.INTRO[:40]) and reply.endswith("What should I call you — Grant, or something else?"),
       "greet → interview intro + first question instead of the greeting")
    ok("Hello Grant." not in [m["text"] for m in ws.of("reply")], "normal greeting not spoken")
    ok(e.interview.active and e.interview.cur == "b1" and pushed, "interview running, UI told")
    hist0 = list(s.history)

    await s.handle_text("Grant is fine.")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"].endswith("Where do you live, and how long have you been there?"), "typed answer → next question")
    await s.handle_text("Exampletown near Sampleville, about six years.")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"] == "Exampletown, got it. What do you like most about it out there?", "follow-up spoken")
    await s.handle_text("The quiet, and room for the shop.")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"].endswith("Where did you grow up?"), "then back to the script")
    await s.handle_text("stop")
    await _turn_done(s)
    ok(e.interview.cur == "b3" and "b3" in db.interview_rows() and db.interview_rows()["b3"]["status"] == "asked",
       "'stop' is not taken as an answer")
    await s.handle_text("Skip.")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"].endswith("When's your birthday?") and db.interview_rows()["b3"]["status"] == "skipped",
       "skip by voice/text")
    ok(s.history == hist0, "interview turns stay out of the 8B chat history")
    await asyncio.sleep(0.3)
    cur = sorted(Path(config.MEMORY_DIR, "conversations").glob("chat-*.jsonl"))[-1]
    recs = [json.loads(x) for x in cur.read_text(encoding="utf-8").splitlines() if x.strip()]
    ok(len(recs) == 3 and all(r.get("mode") == "interview" and r.get("source") == "interview" for r in recs),
       f"3 answers logged as interview exchanges ({len(recs)})")
    ok(recs[0].get("q", "").startswith("What should I call you") and recs[2]["q"].startswith("What do you like most"),
       "each log line carries the question it answers")
    tsrc = [r["source"] for r in db.conn.execute("SELECT source FROM turns")]
    ok(tsrc and set(tsrc) == {"interview"}, "archive rows tagged source=interview")
    ok(M.seed_history(6) == [], "interview exchanges never seed the voice history")

    await s.handle_text("let's continue later")
    await _turn_done(s)
    ok(not e.interview.active and "next time you start me" in ws.of("reply")[-1]["text"], "pause by voice")
    await s.handle_text("What's two plus two?")
    await _turn_done(s)
    ok(len(s.history) == len(hist0) + 2, "after the pause, normal chat goes to the 8B again")
    await s.handle_text("Let's continue the interview.")
    await _turn_done(s)
    ok(e.interview.active and ws.of("reply")[-1]["text"].endswith("When's your birthday?"), "voice resume picks up at b4")
    s.pause_interview()
    ok(not e.interview.active, "Memory tab pause")
    await e.interview.drain(10)
    ok("· interview›" in M.profile_path().read_text(encoding="utf-8"), "paused section distilled into profile.md")

    # greet with the greeting off still starts the interview (app.js sends greet when due)
    config.GREETING_TEXT = ""
    ok(s.interview_due(), "still due after the pause")
    await s.greet()
    await _turn_done(s)
    ok(e.interview.active and "pick up the interview" in ws.of("reply")[-1]["text"], "next launch resumes with a resume line")
    s.pause_interview(for_good=True)
    await s.greet()
    await _turn_done(s)
    ok(not e.interview.active, "ended for good → greet does nothing extra")

    await s.close()
    e.tts.stop()
    M._archive["db"] = None
    db.close()


async def amain():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for n in ("flow", "edges", "distill", "ui", "sess"):
            (d / n).mkdir()
        for n in range(5):
            (d / "edges" / f"f{n}").mkdir()
        (d / "edges" / "short").mkdir(); (d / "edges" / "off").mkdir()
        await t_flow(d / "flow")
        await t_followup_edges(d / "edges")
        await t_distill(d / "distill")
        await t_controls_ui(d / "ui")
        await t_session(d / "sess")


def main():
    t_bank()
    t_controls()
    asyncio.run(amain())
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
