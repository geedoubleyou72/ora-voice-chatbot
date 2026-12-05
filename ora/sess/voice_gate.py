"""Speaker verification, voiceprint enrolment and barge-in hearing (A3, A4 O4).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import asyncio
import base64
import itertools
import logging
import re
import time
import numpy as np
from .. import config, log as logmod
from .. import voicebank
from ..speaker import ENROLL_MIN_S, ENROLL_ROUNDS, ENROLL_WORD_MAX_S, ENROLL_WORD_MIN_S, ROUND_NAMES
from .base import _WHISPER_NOISE

log = logging.getLogger("ora.session")

# A13 S2 "that was me": said within SPEAKER_THAT_WAS_ME_S of an ignored line → that line runs
_CLAIM = re.compile(r"\b(?:that|it) (?:was|is) me\b|\bi was (?:talking|speaking) to you\b|\bthat was me talking\b", re.I)
_CLAIM_MAX_WORDS = 9
VOICE_CLAIM_LEARN_MIN = 0.20   # a line claimed BY VOICE is learned only if it scored at least this (a TV voice
                               # sits lower); the pane's button always learns — that's a deliberate click
_ids = itertools.count(1)


def is_claim(text: str) -> bool:
    t = (text or "").strip()
    return bool(t) and len(t.split()) <= _CLAIM_MAX_WORDS and bool(_CLAIM.search(t))


class VoiceGateMixin:
    # ------------------------------------------------------------ speaker gate (A3)
    def _spk(self):
        return getattr(self.e, "speaker", None)

    def ora_speaking(self) -> bool:
        """Is ORA audible? 2026-10-12 19:54: this used to count from the moment her first clause was
        queued — a second piece of Grant's own sentence ~1 s later was taken as talking over her
        (stop + "Sorry.") before she had made a sound. Now: from her first audio."""
        t = self.turn
        return bool((t is not None and t.first_audio_ms is not None and not t.cancelled) or time.time() < self.speaking_until)

    async def send_speaker_status(self) -> None:
        if self._spk():
            await self.send_json({"type": "speaker_status", **self._spk().status()})

    async def _gate_then_turn(self, audio: np.ndarray) -> None:
        spk = self._spk()
        speaking = self.ora_speaking()
        try:
            r = await spk.check(audio, ora_speaking=speaking, want_emb=True)
        except Exception as exc:
            log.warning("speaker check failed (%s) — letting the utterance through", exc)
            await self.start_turn(audio=audio)
            return
        r["ora_speaking"] = speaking
        e = r.pop("_vec", None)
        if not r["ok"] and (speaking or time.time() - getattr(self, "_barge_at", 0.0) < 3.0) \
                and await self._heard_over_ora(audio, r, "utterance"):
            r["ok"] = r["trusted"] = True                   # talked over ORA: words differ from hers
        if not r["ok"] and self._trusted(r, speaking):
            r["ok"] = r["trusted"] = True
            log.info("voice near-miss %.2f (bar %.2f, %.1fs) passed — verified %.0fs ago", r["score"], r["bar"],
                     r["secs"], time.time() - self._verified_at)
        emb = r.pop("emb", None)
        logmod.jsonl("speaker", {**r, "emb": emb} if emb else r)
        await self.send_json({"type": "speaker", **r})
        if not r["ok"]:
            log.info("utterance ignored: not the enrolled voice (score %.2f < %.2f, %.1fs, ora speaking %s, %d ms)",
                     r["score"], r["bar"], r["secs"], speaking, r["ms"])
            if await self._claim_by_voice(audio):          # S2: "that was me" — itself ignored — runs the line before it
                return
            await self._remember_ignored(audio, e, r)
            return
        if speaking and r.get("secs", 99) <= float(getattr(config, "ECHO_RECHECK_S", 2.0)) and await self._echo_passed(audio, r):
            return                                          # V2: ORA's own short line passed the voiceprint
        if not r.get("trusted"):
            self._verified_at = time.time()
            log.debug("voice match %.2f (bar %.2f, %d ms)", r["score"], r["bar"], r["ms"])   # also in metrics/speaker.jsonl
            self._maybe_learn(e, r, speaking)
        await self.start_turn(audio=audio)

    async def _shadow_score(self, audio: np.ndarray, speaking: bool) -> None:
        """A13 S0: Only me is off — score the line anyway for the data (it was already
        let through). Never raises, never blocks a turn."""
        spk = self._spk()
        try:
            r = await spk.check(audio, ora_speaking=speaking, want_emb=True)
        except Exception as exc:
            log.debug("shadow speaker check failed: %s", exc)
            return
        r["ora_speaking"] = speaking
        e = r.pop("_vec", None)
        logmod.jsonl("speaker", {**r, "shadow": True})
        log.debug("voice (shadow) %.2f (bar %.2f, %.1fs)", r["score"], r["bar"], r["secs"])
        if r["ok"]:
            self._maybe_learn(e, r, speaking)              # S2: the print grows while Only me is still off

    def _trusted(self, r: dict, speaking: bool) -> bool:
        """Short clips score low on ECAPA even for Grant (0.19–0.30 at <1 s, log
        2026-09-22). Mid-conversation, a near miss while ORA is silent is him."""
        return bool(config.SPEAKER_TRUST_S > 0 and not speaking and self._verified_at
                    and time.time() - self._verified_at <= config.SPEAKER_TRUST_S
                    and r["score"] >= r["bar"] - config.SPEAKER_TRUST_RELIEF)

    async def _verify_barge(self) -> None:
        await asyncio.sleep(float(config.BARGE_CHECK_S))   # ~0.65 s of speech in hand by now (preroll incl.)
        self._barge_pending = False
        spk = self._spk()
        audio = self.vad.snapshot()
        if audio.size < int(config.SAMPLE_RATE * 0.4) or not spk or not spk.active():
            return
        try:
            r = await spk.check(audio, ora_speaking=True, want_emb=True)
        except Exception as exc:
            log.warning("barge-in speaker check failed: %s", exc)
            return
        emb = r.pop("emb", None)
        r.pop("_vec", None)                                  # barge snapshots are partial lines — never learned
        logmod.jsonl("speaker", {**r, "barge": True, **({"emb": emb} if emb else {})})
        if not r["ok"]:
            if not self.ora_speaking() or not await self._heard_over_ora(audio, r, "barge-in"):
                await self.send_json({"type": "speaker", **r, "barge": True})
                return
        else:
            log.info("barge-in verified (score %.2f)", r["score"])
        self._verified_at = time.time()
        t = self.turn
        stopped = False
        if t is not None and not t.cancelled:
            await self.abort_turn("barge-in")
            stopped = True
        elif time.time() < self.speaking_until:          # reply finished rendering but still playing
            self.speaking_until = 0.0
            await self.send_json({"type": "cancel", "turn": self._last_turn_id, "reason": "barge-in"})
            stopped = True
        if stopped:
            self._said = ""
            self._barge_at = time.time()
            gap = float(getattr(config, "BARGE_APOLOGY_MIN_GAP_S", 20.0))
            if (config.BARGE_APOLOGY or "").strip():
                if time.time() - getattr(self, "_sorry_at", 0.0) >= gap:
                    self._sorry_at = time.time()
                    await self.start_turn(speak_only=config.BARGE_APOLOGY.strip())
                else:                                        # 2026-10-12: six "Sorry."s in ten seconds
                    log.info("barge-in: apology skipped (last one %.0f s ago, < %.0f s)", time.time() - self._sorry_at, gap)

    # ------------------------------------------------------------ self-learning + "That was me" (A13 S2)
    def _maybe_learn(self, e, r: dict, speaking: bool) -> None:
        """A line ORA took as Grant teaches his print — only if it's long, ORA was
        silent, it isn't a barge-in, and it clears the bar against the ENROLLED clips
        (voicebank.Bank.learn). Saved off the loop."""
        spk = self._spk()
        if e is None or spk is None or not config.SPEAKER_LEARN or speaking or r.get("trusted"):
            return
        if time.time() - getattr(self, "_barge_at", 0.0) < 3.0:
            return
        if r.get("secs", 0.0) < voicebank.LEARN_MIN_S:
            return
        ok, why, b = spk.learn(e, r["secs"], score=r["score"])
        if not ok:
            log.debug("voiceprint: not learned — %s", why)
            return
        log.info("voiceprint learned a line for %s: %.1fs, score %.2f — %s", b.label or b.key, r["secs"], r["score"], why)
        self._save_bank_soon(b)

    def _save_bank_soon(self, b) -> None:
        spk = self._spk()

        async def _save():
            try:
                await asyncio.to_thread(spk.save_learned, b)
            except Exception as exc:
                log.warning("voiceprint: learned clips not saved (%s) — kept in memory, retried on the next one", exc)
                return
            await self.send_speaker_status()
        self._fire(_save())

    def _ignored_ring(self) -> list:
        ring = getattr(self, "_ignored", None)
        if ring is None:
            ring = self._ignored = []
        now = time.time()
        ring[:] = [x for x in ring if now - x["t"] <= float(config.SPEAKER_IGNORED_TTL)]
        return ring

    def _ignored_public(self) -> list:
        return [{k: x[k] for k in ("id", "score", "bar", "secs", "bucket")} | {"ago": round(time.time() - x["t"])}
                for x in reversed(self._ignored_ring())]

    async def send_ignored(self) -> None:
        await self.send_json({"type": "voice_ignored", "items": self._ignored_public(),
                              "ttl": int(config.SPEAKER_IGNORED_TTL)})

    async def _remember_ignored(self, audio: np.ndarray, e, r: dict) -> None:
        """Keep the last few ignored lines (RAM only, SPEAKER_IGNORED_TTL) for ▶ play
        and That was me. Nothing is written to disk."""
        ring = self._ignored_ring()
        ring.append({"id": next(_ids), "t": time.time(), "audio": audio, "e": e, "score": r["score"],
                     "bar": r["bar"], "secs": r["secs"], "bucket": r.get("bucket")})
        del ring[:-max(1, int(config.SPEAKER_IGNORED_KEEP))]
        await self.send_ignored()

    def _recent_ignored(self):
        ring = self._ignored_ring()
        if ring and time.time() - ring[-1]["t"] <= float(config.SPEAKER_THAT_WAS_ME_S):
            return ring[-1]
        return None

    async def _claim_by_voice(self, audio: np.ndarray) -> bool:
        """An ignored clip that says "that was me" right after another ignored line:
        run that earlier line. Transcribes only when such a line is waiting."""
        x = self._recent_ignored()
        if x is None or audio.size > config.SAMPLE_RATE * 4.5:
            return False
        try:
            heard = await self.e.stt.transcribe(audio)
        except Exception as exc:
            log.debug("that-was-me transcript failed: %s", exc)
            return False
        if not is_claim(heard):
            return False
        log.info("voice: %r after an ignored line — running it", heard[:60])
        await self.that_was_me(x["id"], how="voice")
        return True

    async def _claim_in_turn(self, text: str):
        """A turn that IS "that was me" (it passed the gate) with an ignored line in the
        last SPEAKER_THAT_WAS_ME_S: returns that line's audio to answer instead."""
        if not is_claim(text):
            return None
        x = self._recent_ignored()
        if x is None:
            return None
        self._claim_learn(x, how="voice")
        self._ignored_ring().remove(x)
        await self.send_ignored()
        return x["audio"]

    def _claim_learn(self, x: dict, how: str) -> None:
        spk = self._spk()
        self._verified_at = time.time()
        if spk is None or x.get("e") is None:
            return
        if how == "voice" and x["score"] < VOICE_CLAIM_LEARN_MIN:
            log.info("voice: claimed line scored %.2f (< %.2f) — answered, not learned", x["score"], VOICE_CLAIM_LEARN_MIN)
            return
        ok, why, b = spk.learn(x["e"], x["secs"], score=x["score"], src=f"that was me ({how})", force=True)
        log.info("voice: that was me (%s) — %.1fs line, score %.2f: %s", how, x["secs"], x["score"],
                 why if ok else f"not learned, {why}")
        if ok:
            self._save_bank_soon(b)

    async def that_was_me(self, cid, how: str = "button") -> None:
        """Pane button (or the phrase): learn the ignored line and answer it as a turn."""
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            return
        ring = self._ignored_ring()
        x = next((y for y in ring if y["id"] == cid), None)
        if x is None:
            await self.notice("That line is gone — ignored lines are kept for 2 minutes.", "warn")
            await self.send_ignored()
            return
        ring.remove(x)
        self._claim_learn(x, how)
        await self.send_ignored()
        await self.start_turn(audio=x["audio"])

    async def send_ignored_clip(self, cid) -> None:
        """▶ play: the ignored line as 16-bit PCM (base64) for the browser to play."""
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            return
        x = next((y for y in self._ignored_ring() if y["id"] == cid), None)
        if x is None:
            await self.send_json({"type": "voice_clip", "id": cid, "gone": True})
            return
        pcm = (np.clip(np.asarray(x["audio"], dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        await self.send_json({"type": "voice_clip", "id": cid, "rate": int(config.SAMPLE_RATE),
                              "pcm": base64.b64encode(pcm).decode("ascii")})

    async def send_voice_stats(self) -> None:
        spk = self._spk()
        if spk is None:
            return
        try:
            st = await asyncio.to_thread(spk.stats, 7.0)
        except Exception as exc:
            log.warning("voiceprint stats failed: %s", exc)
            st = {"error": str(exc)[:200]}
        await self.send_json({"type": "voiceprint_stats", **st, "ignored_now": self._ignored_public()})

    async def reset_learned(self) -> None:
        spk = self._spk()
        if spk is None:
            return
        try:
            n, who = await asyncio.to_thread(spk.reset_learned)
        except Exception as exc:
            await self.notice(f"Couldn't reset the learned clips: {exc}", "error")
            return
        await self.notice(f"Learned clips reset for {who or 'this mic'} ({n} removed) — your enrolled lines stay."
                          if who else "This mic has no print of its own — nothing to reset.")
        await self.send_speaker_status()
        await self.send_voice_stats()

    # ------------------------------------------------------------ enrollment (A13 v2)
    def _enroll_msg(self, state: str, **kw) -> dict:
        en = self.enroll or {}
        steps = en.get("steps") or []
        i = en.get("i", 0)
        m = {"type": "enroll", "state": state, "step": i, "total": len(steps), "redo": en.get("redo")}
        if steps and i < len(steps):
            r, line = steps[i]
            rd = ENROLL_ROUNDS[r]
            first = [k for k, (rr, _) in enumerate(steps) if rr == r][0]
            m.update({"round": r, "round_name": rd["name"], "say": rd["say"], "short": bool(rd.get("short")),
                      "line": line, "in_round": i - first + 1, "round_total": len(rd["lines"])})
        m.update(kw)
        return m

    async def enroll_start(self, redo=None) -> None:
        """Start enrollment v2 for the mic in use: every round, or one round (`redo` =
        round index) of this mic's existing print."""
        spk = self._spk()
        if spk is None:
            return
        try:
            redo = None if redo is None or redo == "" else int(redo)
        except (TypeError, ValueError):
            redo = None
        if redo is not None and (not 0 <= redo < len(ENROLL_ROUNDS) or spk.current_key() not in spk.banks):
            await self.send_json({"type": "enroll", "state": "error",
                                  "error": "There's no new-style print for this mic to redo — learn your voice first."})
            return
        await self.send_json({"type": "enroll", "state": "loading"})
        if not await spk.ensure_loaded():
            await self.send_json({"type": "enroll", "state": "error", "error": spk.load_error})
            await self.notice(f"Voice matching couldn't start: {spk.load_error}", "error")
            return
        if self.turn is not None:
            await self.abort_turn("enroll")
        rounds = [redo] if redo is not None else range(len(ENROLL_ROUNDS))
        steps = [(r, ln) for r in rounds for ln in ENROLL_ROUNDS[r]["lines"]]
        self.enroll = {"steps": steps, "i": 0, "clips": [], "redo": redo,
                       "key": spk.current_key(), "label": voicebank.mic_name(spk.current_label())}
        log.info("enrollment v2 started on %s (%s, %d lines)", self.enroll["label"] or "Windows default",
                 f"redo round {ROUND_NAMES[redo]}" if redo is not None else "all rounds", len(steps))
        await self.send_json(self._enroll_msg("line"))

    async def enroll_cancel(self) -> None:
        if self.enroll is not None:
            log.info("enrollment cancelled at step %d", self.enroll.get("i", 0))
        self.enroll = None
        await self.send_json({"type": "enroll", "state": "cancelled"})

    async def _enroll_clip(self, audio: np.ndarray) -> None:
        en = self.enroll
        if en is None:
            return
        secs = audio.size / config.SAMPLE_RATE
        r, _line = en["steps"][en["i"]]
        if ENROLL_ROUNDS[r].get("short"):
            if secs < ENROLL_WORD_MIN_S or secs > ENROLL_WORD_MAX_S:
                await self.send_json(self._enroll_msg("retry", reason=(
                    "Didn't catch it — say the word a little louder." if secs < ENROLL_WORD_MIN_S
                    else f"That was {secs:.1f} s — just the one word, then pause.")))
                return
        elif secs < ENROLL_MIN_S:
            await self.send_json(self._enroll_msg("retry", reason=f"That was {secs:.1f} s — read the whole line."))
            return
        e = await self._spk().embed(audio)
        if self.enroll is not en:        # cancelled while embedding
            return
        en["clips"].append((r, e, secs))
        en["i"] += 1
        log.info("enrollment clip %d/%d (%s, %.1fs)", en["i"], len(en["steps"]), ENROLL_ROUNDS[r]["id"], secs)
        if en["i"] < len(en["steps"]):
            await self.send_json(self._enroll_msg("line"))
            return
        await self._enroll_finish(en)

    async def _enroll_finish(self, en: dict) -> None:
        spk = self._spk()
        self.enroll = None
        if en["redo"] is not None and en["key"] in spk.banks:
            bank = spk.banks[en["key"]]
            bank.replace_round(en["redo"], [c[1] for c in en["clips"]], [c[2] for c in en["clips"]])
        else:
            bank = voicebank.Bank(en["key"], en["label"], [c[1] for c in en["clips"]],
                                  [{"secs": round(float(c[2]), 2), "round": int(c[0])} for c in en["clips"]])
        rep = bank.recompute(config.SPEAKER_TOPK, ROUND_NAMES)
        try:
            spk.save_bank(bank)
        except Exception as exc:
            log.error("voiceprint not saved: %s", exc)
            await self.send_json({"type": "enroll", "state": "error", "error": f"Couldn't save the voiceprint: {exc}"})
            return
        archived = spk.archive_legacy() if spk.legacy is not None else None
        await self.send_json({"type": "enroll", "state": "done", "quality": rep["quality"], "p10": rep["p10"],
                              "median": rep["median"], "worst": rep["worst"], "bars": rep["bars"],
                              "rounds": rep["rounds"], "mic": bank.label or "Windows default", "n": bank.n,
                              "redo": en["redo"], "archived": bool(archived)})
        await self.send_speaker_status()
        weak = [x["name"] for x in rep["rounds"] if x["weak"]]
        bars = " · ".join(f"{k} {v:.2f}" for k, v in rep["bars"].items())
        await self.notice(f"Voiceprint saved for {bank.label or 'this mic'} ({rep['quality']}) — bars {bars}."
                          + (f" Redo {', '.join(weak)} for a sturdier print." if weak else ""))

    def _is_echo(self, heard: str) -> bool:
        """Is this transcript ORA's own voice coming back through the mic? (her voice is
        cloned from Grant's, so the voiceprint can't tell — the words can)."""
        words = re.findall(r"[a-z0-9']+", (heard or "").lower())
        words = [w for w in words if len(w) > 1 or w in ("i", "a")]
        if not words or " ".join(words) in _WHISPER_NOISE:
            return True                        # nothing intelligible / a Whisper noise hallucination: don't stop
        said = set(re.findall(r"[a-z0-9']+", (getattr(self, "_said", "") or "").lower()))
        hits = sum(1 for w in words if w in said)
        return hits / len(words) >= float(config.BARGE_ECHO_OVERLAP) and len(words) >= 2 or (len(words) == 1 and words[0] in said)

    async def _echo_passed(self, audio: np.ndarray, r: dict) -> bool:
        """A12 V2 (2026-10-12 18:26): ORA's own "Let me look." came back through the mic, scored
        over the short-line bar (her voice is cloned) and cut her off as a new turn. A short line
        heard while she talks is checked against her words before it can interrupt."""
        try:
            heard = await self.e.stt.transcribe(audio)
        except Exception as exc:
            log.warning("echo check failed (%s) — letting the line through", exc)
            return False
        if heard and self._is_echo(heard):
            log.info("utterance ignored: passed the voiceprint (%.2f ≥ %.2f, %.1fs) but heard %r = ORA's own words (echo)",
                     r["score"], r["bar"], r["secs"], heard[:80])
            return True
        return False

    async def _heard_over_ora(self, audio: np.ndarray, r: dict, where: str) -> bool:
        """Voiceprint said no while ORA was talking. Transcribe and compare with what she's
        saying: different words = Grant talking over her (accept); same words = her echo."""
        try:
            heard = await self.e.stt.transcribe(audio)
        except Exception as exc:
            log.warning("%s: transcript check failed (%s) — not interrupting", where, exc)
            return False
        echo = self._is_echo(heard)
        log.info("%s: voiceprint %.2f < %.2f, heard %r → %s", where, r["score"], r["bar"], heard[:80],
                 "ORA's own echo, keep talking" if echo else "you talking over ORA — stop")
        return not echo
