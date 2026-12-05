"""A10.2b — the one-time first-run interview.

ORA asks ~90 scripted questions in 10 sections (memory/interview_bank.json),
with at most one local-model follow-up per answer. Voice-led; typing goes
through the same path. Every answer is kept verbatim (ora.db `interview`
table + the archive), and each finished section is distilled by the local
model into profile.md lines tagged ‹date · interview› (applied immediately).

Spoken controls: "skip" · "go back" · "repeat that" · "let's continue later"
(pauses; the interview resumes on the next start). Memory tab: start/resume,
pause, redo a section, end it for good.

Turns are two-phase: `plan = await iv.answer(text)` stores what Grant said and
works out the reply; the session speaks it and calls `iv.commit(plan)`. If
Grant talks over ORA before a reply is committed, his next words are added to
the same answer instead of being taken as the answer to a question he never
heard.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import config, episodes, profile

log = logging.getLogger("ora.interview")

HERE = Path(__file__).resolve().parent.parent
BANK_PATH = HERE / "memory" / "interview_bank.json"
DONE = ("answered", "skipped")
SOURCE = "interview"

INTRO = ("Before we get going, I'd like to get to know you properly. It's a long one — about forty-five minutes "
         "to an hour, in ten parts. Answer out loud or type, whichever you like. Say skip to pass on a question, "
         "go back to change an answer, or let's continue later, and I'll pick up right there next time.")
OUTRO = ("And that's the whole interview. Thank you, Grant — I'll keep all of it, and you can read or change "
         "what I took from it in the Memory tab.")
ACKS = ("Got it.", "Thanks.", "Okay.", "Noted.", "Good to know.", "Understood.", "Thank you.", "Right.")

_W = r"(?:\s+(?:please|now|then|ora))*\s*[.!?]*\s*$"
PAUSE = re.compile(r"\b(?:let'?s\s+)?(?:continue|carry\s+on|pick\s+(?:this|it)\s+(?:back\s+)?up|finish(?:\s+(?:this|it|the\s+rest))?|"
                   r"do\s+(?:this|the\s+rest)|keep\s+going)\s+(?:later|another\s+time|tomorrow|next\s+time)\b|"
                   r"\bpause(?:\s+(?:the|this))?\s+interview\b|\b(?:stop|end)\s+(?:the|this)\s+interview\b|"
                   r"\b(?:that'?s\s+)?enough\s+(?:for\s+(?:now|today)|questions)\b|^\s*not\s+(?:now|today|right\s+now)\s*[.!]*\s*$", re.I)
SKIP = re.compile(r"^\s*(?:(?:hey\s+)?ora[,.]?\s+)?(?:ok(?:ay)?[,.]?\s+)?(?:skip(?:\s+(?:it|that|this|this\s+question|the\s+question))?(?:\s+one)?|"
                  r"pass|next(?:\s+(?:question|one))?|move\s+on|let'?s\s+move\s+on|no\s+comment|"
                  r"i'?d\s+rather\s+not(?:\s+(?:say|answer(?:\s+that)?|talk\s+about\s+(?:it|that)))?)" + _W, re.I)
BACK = re.compile(r"^\s*(?:(?:hey\s+)?ora[,.]?\s+)?(?:wait[,.]?\s+)?(?:let'?s\s+|can\s+we\s+)?(?:go\s+back(?:\s+(?:one|a\s+question))?|back\s+up|"
                  r"previous\s+question|(?:the\s+)?last\s+question|change\s+(?:my|that)\s+(?:last\s+)?answer)" + _W, re.I)
RESUME = re.compile(r"\b(?:continue|resume|start|restart|pick\s+up|back\s+to|do|finish|get\s+back\s+to)\s+(?:the\s+|my\s+|our\s+|with\s+the\s+)?"
                    r"(?:personal\s+|first[- ]run\s+)?interview\b", re.I)
REPEAT = re.compile(r"^\s*(?:(?:can|could)\s+you\s+)?(?:repeat(?:\s+(?:that|it|the\s+question))?|say\s+(?:that|it)\s+again|"
                    r"what\s+was\s+the\s+question|come\s+again|pardon|sorry|what)" + _W, re.I)

FOLLOW_SYSTEM = """You are ORA, a voice assistant interviewing your user, Grant, to get to know him. He just answered one question.
Reply with ONLY a JSON object: {"ack": "...", "follow_up": "..."}
- ack: a short, natural spoken reaction to his answer (at most 12 words). Refer to something he actually said. No question, no flattery, no exclamation marks.
- follow_up: ONE short, specific question (at most 20 words) that digs into something he mentioned — or "" when his answer was already complete, vague on purpose, or he seemed reluctant.
- Never ask about anything he did not mention. Never repeat the original question. Plain words, no emoji."""

DISTILL_SYSTEM = """You turn Grant's interview answers into short profile lines for ORA, his voice assistant.
Rules:
- Only facts he actually stated. No guesses, no feelings or reasons he did not say.
- One fact per line, under 120 characters, plain and specific. Do not start with "Grant" (write "Works as …", "Wife is named …").
- Keep names, places, times and numbers exactly as he said them.
- Leave out anything he skipped, refused or was unsure about.
RULE
Reply with ONLY a JSON object: {"lines": ["...", "..."]}"""
DISTILL_RULE = "- These answers belong under the profile section \"SECTION\"."
DISTILL_RULE_TALK = ("- These answers are about how ORA should talk to him: write each line as a rule for ORA "
                     "(e.g. \"Keep answers short unless he asks for detail\", \"Call him Grant\").")


# ===================================================================== bank ===
@dataclass
class Question:
    id: str
    text: str
    key: str
    followup: bool
    section: str


@dataclass
class Section:
    id: str
    name: str            # profile.md section
    title: str
    intro: str
    questions: List[Question] = field(default_factory=list)


class Bank:
    def __init__(self, data: dict):
        self.sections: List[Section] = []
        self.order: List[Question] = []
        seen = set()
        for sd in data.get("sections") or []:
            sec = Section(str(sd["id"]), profile.canon(str(sd.get("name") or sd["id"])),
                          str(sd.get("title") or sd.get("name") or sd["id"]), str(sd.get("intro") or ""))
            for qd in sd.get("questions") or []:
                qid = str(qd["id"])
                if qid in seen or "+" in qid or not str(qd.get("q") or "").strip():
                    raise ValueError(f"interview bank: bad or duplicate question id {qid!r}")
                seen.add(qid)
                q = Question(qid, str(qd["q"]).strip(), str(qd.get("key") or qid), bool(qd.get("f")), sec.id)
                sec.questions.append(q)
                self.order.append(q)
            if sec.questions:
                self.sections.append(sec)
        if not self.order:
            raise ValueError("interview bank has no questions")
        self.by_id: Dict[str, Question] = {q.id: q for q in self.order}
        self.by_sec: Dict[str, Section] = {s.id: s for s in self.sections}

    def section(self, sid: str) -> Section:
        return self.by_sec[sid]

    def find_section(self, name: str) -> Optional[Section]:
        n = (name or "").strip().lower()
        for s in self.sections:
            if n in (s.id.lower(), s.name.lower(), s.title.lower()):
                return s
        return None


def load_bank(path: Path = BANK_PATH) -> Bank:
    with open(path, encoding="utf-8") as fh:
        return Bank(json.load(fh))


# ===================================================================== plan ===
@dataclass
class Plan:
    say: str
    kind: str                                  # start | resume | answer | followup | skip | back | repeat | pause | done
    next_qid: Optional[str] = None             # the main question being asked after this reply
    follow: Optional[str] = None               # a follow-up (about next_qid) instead of the question itself
    reopen: Optional[str] = None               # "go back": this question opens again
    finished: List[str] = field(default_factory=list)   # section ids just completed
    pause: bool = False
    done: bool = False
    answered: bool = False                     # Grant's words were stored as an answer


def _join(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _now() -> str:
    from .memdb import now_iso
    return now_iso()


# ================================================================ interview ===
class Interview:
    """`db_fn()` → the open MemDB (None until the archive is up); `llm` has
    stream_chat / complete; `profile_path_fn()` → memory/profile.md."""

    def __init__(self, db_fn: Callable[[], object], llm=None, *, profile_path_fn: Callable[[], Path],
                 bank: Optional[Bank] = None, log_fn: Optional[Callable[..., None]] = None):
        self.db_fn = db_fn
        self.llm = llm
        self.profile_path_fn = profile_path_fn
        self.log_fn = log_fn                   # memory._profile_log(section, line, source, action)
        try:
            self.bank = bank or load_bank()
        except Exception as exc:
            log.error("interview: question bank unusable (%s) — interview off", exc)
            self.bank = None
        self.active = False
        self.cur: Optional[str] = None
        self.follow: Optional[str] = None
        self.fresh = True
        self._acks = 0
        self._pending: List[str] = []
        self._task: Optional[asyncio.Task] = None
        self.on_change: Optional[Callable[[], None]] = None
        self.distilling: Optional[str] = None

    # ---------------------------------------------------------------- state
    def _db(self):
        try:
            return self.db_fn() if self.db_fn else None
        except Exception:
            return None

    def available(self) -> bool:
        return bool(getattr(config, "INTERVIEW_ENABLED", True)) and self.bank is not None and self._db() is not None

    def rows(self) -> dict:
        db = self._db()
        if db is None:
            return {}
        try:
            return db.interview_rows()
        except Exception:
            log.exception("interview: could not read state")
            return {}

    def _open(self, rows: dict) -> List[Question]:
        return [q for q in self.bank.order if (rows.get(q.id) or {}).get("status") not in DONE]

    def completed(self) -> bool:
        db = self._db()
        return bool(db and db.kv_get("interview.completed"))

    def due(self) -> bool:
        """Start (or resume) automatically on this launch?"""
        return self.available() and not self.completed() and bool(self._open(self.rows()))

    def status(self) -> dict:
        if not self.available():
            return {"available": False, "state": "off"}
        rows = self.rows()
        total = len(self.bank.order)
        done = sum(1 for q in self.bank.order if (rows.get(q.id) or {}).get("status") in DONE)
        answered = sum(1 for q in self.bank.order if (rows.get(q.id) or {}).get("status") == "answered")
        db = self._db()
        secs = []
        for s in self.bank.sections:
            st = [(rows.get(q.id) or {}).get("status") for q in s.questions]
            secs.append({"id": s.id, "title": s.title, "name": s.name, "total": len(s.questions),
                         "done": sum(1 for x in st if x in DONE), "answered": sum(1 for x in st if x == "answered"),
                         "distilled": bool(db and db.kv_get(f"interview.distilled.{s.id}")),
                         "distilling": self.distilling == s.id})
        comp = self.completed()
        state = ("running" if self.active else "done" if comp or done == total
                 else "new" if not any(r.get("status") in DONE for r in rows.values()) else "paused")
        cur = None
        q = self.bank.by_id.get(self.cur) if self.active and self.cur else None
        if q is None and state in ("paused", "new"):
            op = self._open(rows)
            q = op[0] if op else None
        if q is not None:
            s = self.bank.section(q.section)
            cur = {"qid": q.id, "section": s.id, "title": s.title, "n": s.questions.index(q) + 1, "of": len(s.questions),
                   "question": self.follow if (self.active and self.follow) else q.text}
        return {"available": True, "state": state, "total": total, "done": done, "answered": answered,
                "skipped": done - answered, "sections": secs, "current": cur, "completed": comp}

    def _changed(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                log.debug("interview: on_change failed", exc_info=True)

    def _ack(self) -> str:
        self._acks += 1
        return ACKS[self._acks % len(ACKS)]

    # ---------------------------------------------------------------- start
    def start(self) -> Plan:
        rows = self.rows()
        op = self._open(rows)
        if not op:
            return Plan("We've already done the whole interview. You can redo any part of it from the Memory tab.",
                        "done", done=True)
        q = op[0]
        sec = self.bank.section(q.section)
        fresh = not any(r.get("status") in DONE for r in rows.values())
        if fresh:
            return Plan(_join(INTRO, sec.intro, q.text), "start", next_qid=q.id)
        left = sum(1 for x in sec.questions if x in op)
        if q is sec.questions[0] or left == len(sec.questions):
            say = _join("Let's pick up the interview where we left off.", sec.intro, q.text)
        else:
            say = _join(f"Let's pick up the interview where we left off — {sec.title.lower()}, "
                        f"{left} question{'s' if left != 1 else ''} to go in this part.", q.text)
        return Plan(say, "resume", next_qid=q.id)

    # --------------------------------------------------------------- answer
    async def answer(self, text: str) -> Optional[Plan]:
        text = _clean(text)
        if not self.active or not self.cur or not text or self.bank is None:
            return None
        q = self.bank.by_id[self.cur]
        words = len(text.split())
        if words <= 10 and PAUSE.search(text):
            return self.pause_plan()
        if SKIP.match(text):
            if not self.follow:
                self._store(q.id, q.section, q.text, "skipped", None)
            log.info("interview: %s skipped%s", q.id, " (follow-up)" if self.follow else "")
            return self._advance(q, "Okay." if self.follow else "Sure, skipping that.", kind="skip")
        if BACK.match(text):
            return self._back(q)
        if REPEAT.match(text) and words <= 6:
            return Plan(self.follow or q.text, "repeat", next_qid=q.id, follow=self.follow)

        # an answer (or more of one, if Grant kept talking before the reply was committed)
        self._record(q, text)
        ack, fu = "", ""
        if (not self.follow and q.followup and words >= 3 and self.llm is not None
                and getattr(config, "INTERVIEW_FOLLOWUPS", True)):
            ack, fu = await self._followup(q, self._answer_of(q.id) or text)
        plan = Plan(_join(ack, fu), "followup", next_qid=q.id, follow=fu) if fu else self._advance(q, ack or self._ack())
        plan.answered = True
        return plan

    def _answer_of(self, qid: str) -> str:
        return ((self.rows().get(qid) or {}).get("answer") or "").strip()

    def _store(self, qid: str, sid: str, question: str, status: str, answer: Optional[str]) -> None:
        db = self._db()
        if db is None:
            return
        try:
            db.interview_set(qid, sid, question, status, answer, _now())
        except Exception:
            log.exception("interview: could not store %s", qid)

    def _record(self, q: Question, text: str) -> None:
        qid, question = (f"{q.id}+f", self.follow) if self.follow else (q.id, q.text)
        if not self.fresh:
            old = self._answer_of(qid)
            if old:
                text = f"{old} {text}"
        self._store(qid, q.section, question, "answered", text)
        self.fresh = False
        log.info("interview: %s answered (%d words)", qid, len(text.split()))

    def _advance(self, q: Question, ack: str, kind: str = "answer") -> Plan:
        rows = self.rows()
        op = self._open(rows)
        sec = self.bank.section(q.section)
        finished = [sec.id] if not any(x.section == sec.id for x in op) else []
        if not op:
            return Plan(_join(ack, OUTRO), "done", finished=finished, done=True)
        nxt = op[0]
        if nxt.section != q.section:
            ns = self.bank.section(nxt.section)
            parts_left = len({x.section for x in op})
            bridge = (f"That's {sec.title[0].lower() + sec.title[1:]} done — {parts_left} part{'s' if parts_left != 1 else ''} to go."
                      if finished else "")
            return Plan(_join(ack, bridge, ns.intro, nxt.text), kind, next_qid=nxt.id, finished=finished)
        return Plan(_join(ack, nxt.text), kind, next_qid=nxt.id, finished=finished)

    def _back(self, q: Question) -> Plan:
        if self.follow:
            return Plan(_join("Sure.", q.text), "back", next_qid=q.id, reopen=q.id)
        rows = self.rows()
        i = self.bank.order.index(q)
        prev = next((x for x in reversed(self.bank.order[:i]) if (rows.get(x.id) or {}).get("status") in DONE), None)
        if prev is None:
            return Plan(_join("That was the first one.", q.text), "repeat", next_qid=q.id)
        old = (rows.get(prev.id) or {}).get("answer")
        lead = "Sure, going back." + (" You said: " + _short(old) + "." if old else "")
        return Plan(_join(lead, prev.text), "back", next_qid=prev.id, reopen=prev.id)

    def pause_plan(self) -> Plan:
        st = self.status()
        left = st.get("total", 0) - st.get("done", 0)
        return Plan(f"No problem — we'll pick up right here next time you start me. {left} question"
                    f"{'s' if left != 1 else ''} to go.", "pause", pause=True)

    # --------------------------------------------------------------- commit
    def commit(self, plan: Plan) -> None:
        """The reply is on its way to the speakers: move the interview on."""
        db = self._db()
        if plan.pause or plan.done:
            self.active, self.cur, self.follow = False, None, None
            if db is not None:
                try:
                    db.kv_set("interview.paused" if plan.pause else "interview.completed", _now())
                    if plan.done:
                        db.kv_set("interview.paused", None)
                except Exception:
                    log.exception("interview: state write failed")
            log.info("interview: %s", "paused" if plan.pause else "complete")
            for s in plan.finished:
                self.queue_distill(s)
            for s in self.dirty_sections():
                self.queue_distill(s)
        else:
            self.active = True
            self.cur, self.follow = plan.next_qid, plan.follow
            q = self.bank.by_id.get(plan.next_qid or "")
            if q is not None and not plan.follow:
                st = (self.rows().get(q.id) or {}).get("status")
                if plan.reopen == q.id or st not in DONE:
                    self._store(q.id, q.section, q.text, "asked", None)
            if plan.kind in ("start", "resume") and db is not None:
                try:
                    if not db.kv_get("interview.started"):
                        db.kv_set("interview.started", _now())
                except Exception:
                    pass
            for s in plan.finished:
                self.queue_distill(s)
        self.fresh = True
        self._changed()

    # ----------------------------------------------------------- UI controls
    def stop(self, *, for_good: bool = False) -> None:
        """Memory tab: pause (resumes next launch) or end it for good."""
        was = self.active
        self.active, self.cur, self.follow = False, None, None
        db = self._db()
        if db is not None:
            try:
                db.kv_set("interview.completed" if for_good else "interview.paused", _now())
            except Exception:
                log.exception("interview: state write failed")
        if was or for_good:
            log.info("interview: %s from the Memory tab", "ended for good" if for_good else "paused")
        for s in self.dirty_sections():
            self.queue_distill(s)
        self._changed()

    def redo(self, sid: str) -> bool:
        """Memory tab › Redo: that section's questions open again (old answers
        stay in the archive; its interview lines in profile.md are replaced on
        the next distill)."""
        sec = self.bank.find_section(sid) if self.bank else None
        db = self._db()
        if sec is None or db is None:
            return False
        if self.active:
            self.stop()
        try:
            db.interview_reset(sec.id)
            db.kv_set(f"interview.distilled.{sec.id}", None)
            db.kv_set("interview.completed", None)
        except Exception:
            log.exception("interview: redo failed")
            return False
        log.info("interview: section %r opened again (redo)", sec.id)
        self._changed()
        return True

    # ----------------------------------------------------------- follow-ups
    async def _followup(self, q: Question, answer: str) -> Tuple[str, str]:
        sec = self.bank.section(q.section)
        msgs = [{"role": "system", "content": FOLLOW_SYSTEM},
                {"role": "user", "content": f"Section: {sec.title}\nQuestion: {q.text}\nHis answer: {answer[:1500]}"}]
        self.hold()                           # the voice reply comes first
        t0 = time.perf_counter()
        try:
            raw = await episodes.ask(self.llm, msgs, int(getattr(config, "INTERVIEW_FOLLOWUP_TOKENS", 120)), 0.4,
                                     float(getattr(config, "INTERVIEW_FOLLOWUP_TIMEOUT_S", 6.0)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.info("interview: follow-up for %s skipped (%s) after %.0f ms", q.id, type(exc).__name__ or exc,
                     (time.perf_counter() - t0) * 1000)
            return "", ""
        finally:
            self.kick()
        data = episodes.parse_json(raw) or {}
        ack = _clean(str(data.get("ack") or ""))
        fu = _clean(str(data.get("follow_up") or data.get("followup") or ""))
        if len(ack) > 120 or "?" in ack:
            ack = ""
        if fu and (not fu.endswith("?") or len(fu) > 180 or profile.similar(fu, q.text, 0.7)):
            fu = ""
        log.info("interview: follow-up for %s in %.0f ms → %s", q.id, (time.perf_counter() - t0) * 1000,
                 repr(fu[:80]) if fu else "none")
        return ack, fu

    # ------------------------------------------------------------- distill
    def section_rows(self, sid: str, rows: Optional[dict] = None) -> List[dict]:
        rows = self.rows() if rows is None else rows
        out = []
        for q in self.bank.section(sid).questions:
            for qid in (q.id, f"{q.id}+f"):
                r = rows.get(qid)
                if r and r.get("status") == "answered" and (r.get("answer") or "").strip():
                    out.append(dict(r, key=q.key))
        return out

    def dirty_sections(self) -> List[str]:
        """Sections with answers newer than their last distill."""
        if self.bank is None:
            return []
        db, rows = self._db(), self.rows()
        out = []
        for s in self.bank.sections:
            rs = self.section_rows(s.id, rows)
            if not rs:
                continue
            done = db.kv_get(f"interview.distilled.{s.id}") if db else None
            if done != _signature(rs):
                out.append(s.id)
        return out

    def queue_distill(self, sid: str) -> None:
        if sid not in self._pending:
            self._pending.append(sid)
        self.kick()

    def kick(self) -> None:
        if not self._pending or (self._task is not None and not self._task.done()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._distill_loop(), name="ora-interview-distill")

    def hold(self) -> None:
        """A voice reply needs the local model now — stop the distill (it is
        re-queued and runs again when the model is free)."""
        t = self._task
        if t is not None and not t.done() and t is not asyncio.current_task():
            t.cancel()

    async def drain(self, timeout: float = 30.0) -> None:
        """Tests / shutdown: wait for queued distills."""
        t0 = time.time()
        while (self._pending or (self._task and not self._task.done())) and time.time() - t0 < timeout:
            self.kick()
            await asyncio.sleep(0.02)

    async def close(self) -> None:
        self.hold()
        if self._task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._task), 0.5)
            except BaseException:
                pass

    async def _distill_loop(self) -> None:
        order = [s.id for s in self.bank.sections]
        while self._pending:
            self._pending.sort(key=lambda x: order.index(x) if x in order else 99)
            sid = self._pending.pop(0)
            self.distilling = sid
            try:
                await self.distill(sid)
            except asyncio.CancelledError:
                if sid not in self._pending:
                    self._pending.insert(0, sid)
                log.info("interview: distill of %s paused for a voice reply", sid)
                self.distilling = None
                raise
            except Exception:
                log.exception("interview: distill of %s failed", sid)
            self.distilling = None
            self._changed()

    async def distill(self, sid: str) -> int:
        """One section's answers → profile.md lines (local model; key: answer
        lines if it fails). Returns lines written."""
        sec = self.bank.section(sid)
        rows = self.section_rows(sid)
        if not rows:
            return 0
        sig = _signature(rows)
        said = " ".join(r["answer"] for r in rows)
        t0 = time.perf_counter()
        lines: List[str] = []
        via = "fallback"
        if self.llm is not None:
            rule = DISTILL_RULE_TALK if sec.name == profile.TALK else DISTILL_RULE.replace("SECTION", sec.name)
            qa = "\n".join(f"Q: {r['question']}\nA: {r['answer'][:1200]}" for r in rows)
            msgs = [{"role": "system", "content": DISTILL_SYSTEM.replace("RULE", rule)},
                    {"role": "user", "content": f"Section: {sec.title}\n\n{qa[:9000]}"}]
            try:
                raw = await episodes.ask(self.llm, msgs, int(getattr(config, "INTERVIEW_DISTILL_TOKENS", 700)), 0.2,
                                         float(getattr(config, "INTERVIEW_DISTILL_TIMEOUT_S", 90)))
                data = episodes.parse_json(raw) or {}
                for x in data.get("lines") or []:
                    x = _clean(str(x)).lstrip("-•* ").rstrip(".")
                    if not x or len(x) > 160:
                        continue
                    if not grounded(x, said):
                        log.info("interview: dropped ungrounded line %r", x[:80])
                        continue
                    lines.append(x)
                via = "local model"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("interview: distill of %s via the local model failed (%s) — keeping the answers as written",
                            sid, exc)
        if not lines:
            via = "fallback"
            lines = [f"{r['key']}{' (more)' if r['qid'].endswith('+f') else ''}: {_short(r['answer'], 150)}" for r in rows]
        lines = lines[:int(getattr(config, "INTERVIEW_LINES_PER_SECTION", 16))]
        path = self.profile_path_fn()
        written = profile.replace_source(path, sec.name, SOURCE, lines)
        db = self._db()
        if db is not None:
            db.kv_set(f"interview.distilled.{sid}", sig)
        if self.log_fn:
            for x in written:
                try:
                    self.log_fn(sec.name, x, SOURCE, "add")
                except Exception:
                    pass
        log.info("interview: %s → %d profile line(s) under %r (%s, %.0f ms)", sid, len(written), sec.name, via,
                 (time.perf_counter() - t0) * 1000)
        return len(written)


def _signature(rows: List[dict]) -> str:
    """What a distill covered: changes whenever an answer is added, edited or reopened."""
    import hashlib
    h = hashlib.sha1()
    for r in rows:
        h.update(f"{r.get('qid')}\x1f{r.get('answer')}\x1e".encode("utf-8"))
    return h.hexdigest()[:16]


_NAMEISH = re.compile(r"\b(?:[A-Z][a-zA-Z'’-]+|\d[\d:.,/-]*)\b")


def grounded(fact: str, said: str) -> bool:
    """A distilled line must share a real word with what Grant said — or a
    name/number he said (episodes.grounded treats 'Grant' as a stop word)."""
    if episodes.grounded(fact, said):
        return True
    low = said.lower()
    toks = [m for m in _NAMEISH.finditer(fact) if m.start() > 0 or m.group(0)[0].isdigit()]   # skip the capital of the first word
    return any(len(m.group(0)) >= 2 and re.search(r"\b" + re.escape(m.group(0).lower()) + r"\b", low) for m in toks)


def _short(text: Optional[str], n: int = 90) -> str:
    t = _clean(text or "").rstrip(".")
    return t if len(t) <= n else t[: n - 1].rsplit(" ", 1)[0] + "…"
