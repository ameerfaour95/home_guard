"""Assistant v3: understand -> act -> write -> supervise, one owner message at a time (report §8).

    message ─▶ [UNDERSTAND] cheap model, acts JSON with quoted slots (acts.py, prompts.UNDERSTAND)
            ─▶ [ACT] deterministic handlers for state (handlers.py) + the obvious first look (handlers.prefetch)
            ─▶ [WRITE] persona + examples; may call read tools within a budget (skills.py, prompts.WRITER)
            ─▶ [SUPERVISE] code checks + a small critic -> one rewrite -> Hebrew template (supervisor.py)
            ─▶ Telegram, the turn saved with its acts, receipts and supervisor trace

It is a subclass of the v2 agent so everything around the message (alerts noted into the chat, the 🏷️ tag path,
Undo, the memory buttons, proposals) is the same code the box runs; only ``_handle`` - the doom-loop chain of
regex short-circuits, two models and six post-hoc guards - is replaced. Selected by box.yaml ``assistant: v3``.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import random
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..brain import known_memory as km
from ..brain.agent import AgentReply, OwnerAgentV2, _object, _tag_undo_rows, _undo_token
from ..brain.memory import ChatState
from ..brain.receipts import DONE, REQUESTED, Receipt
from ..brain.registry import current_camera, resolve_camera
from ..brain.tools import Services, ToolContext, known_rows
from . import arrival
from . import vehicles
from . import context as cx
from . import handlers as hd
from . import historian
from . import prompts
from ...prompts import fill, load
from .acts import SCHEMA, Act, Understanding, quoted, validate
from .llm import parse_json
from .memory_view import MemoryView
from .skills import CHAT_BUDGET, INVESTIGATE_BUDGET, Toolbox, loop
from .supervisor import (CRITIC_SCHEMA, code_checks, critic_messages, log_intervention, sanitize, times_in)

log = logging.getLogger("box.assistant_v3")

ACK = ("👍",)
STOP_REPEATING = ("צודק, לא אחזור על זה.", "סגור, לא אחזור על זה.", "צודק, הפסקתי.")
GREETING = ("היי 👋", "היי, הכול שקט פה.", "היי 👋 הכול בסדר.")
ESCALATIONS_PER_DAY = 3
COMPLAINT_HINTS = {
    "repetition": "הוא אומר שחזרת על עצמך: \"צודק, לא אחזור על זה.\" או דומה, וזהו.",
    "irrelevant": "הוא אומר שהזכרת משהו לא קשור: \"צודק, זה לא קשור\" + סליחה קצרה. אל תסביר אותו ואל תזכיר אותו שוב.",
    "unwanted_question": "השאלה הקודמת שלך הייתה מיותרת: תגיד את זה במילים פשוטות.",
    "wrong_fact": "טעית בעובדה: תגיד מה היה לא נכון ומה נכון עכשיו.",
    "ignored_memory": "זה כבר היה אצלך: \"צודק\" + מה פספסת במשפט אחד + התיקון.",
    "too_many_alerts": "הוא מתלונן על הודעות מיותרות: \"צודק\" + על מה שתקין לא אמורה להגיע אליו הודעה.",
    "no_explanation": "הוא רוצה הסבר: תן אותו עכשיו מהראיות (מה רואים ואיפה).",
    "bad_wording": "הניסוח שלך היה גרוע: תגיד בפשטות מה התכוונת.",
    "other": "\"צודק\"/\"סליחה\" + מה היה לא בסדר במילים פשוטות (בלי לצטט את ההודעה הקודמת שלך).",
}
FIX_TEXT = {
    "english": "יש מילים באנגלית; כתוב הכול בעברית.",
    "internal_id": "יש מזהה פנימי; כתוב את שם המצלמה או את השעה במקום.",
    "closing_offer": "בלי משפט סיום/הצעה.",
    "generic_question": "בלי שאלה כללית או הצעה; תגיד מה עשית או מה ראית.",
    "empty_empathy": "בלי 'אני מבין'; תגיד מה היה לא בסדר ומה עשית.",
    "repetition": "חזרת על משפט ששלחת כבר; תגיד רק מה שחדש.",
    "memory_recital": "הזכרת משהו מהזיכרון שלא קשור למה שהוא אמר; תוריד את זה.",
    "invented_time": "כתבת שעה שאין לה מקור; תוריד אותה.",
    "unbacked_claim": "כתבת שעשית/שמרת/שלחת משהו שלא נעשה בתור הזה; אל תטען את זה.",
    "question": "אל תשאל שאלה.",
    "too_long": "ארוך מדי; משפט או שניים.",
    "internal_state": "אל תדווח מה לא עשית או מה לא נשמר; תגיד רק מה רלוונטי לו.",
    "meta": "כתבת הערות לעצמך; כתוב רק את ההודעה עצמה.",
    "jargon": "בלי ז'רגון ('התרעה צפויה', 'תיוג'); מילים פשוטות.",
    "plate_claim": "כתבת שקראת או בדקת מספר רכב; מספר רכב רק מקורא הלוחיות, ואין לך קריאה כזאת. תגיד שהמספר לא נקרא.",
}
REPAIR_ISSUES = ("unwanted_question", "ignored_memory", "irrelevant", "wrong_fact")
REPAIR_SEC = 20 * 60.0
NO_REPAIR = ("repetition", "too_many_alerts", "bad_wording", "no_explanation")
REPAIRABLE = ("place_fact", "person_mark", "activity_explain", "camera_fact")
_INVESTIGATE = re.compile(r"מה קרה|תבדוק|בדוק|מה היה|במשך|הלילה|אתמול|מהבוקר|כל היום|היום")


class AssistantV3(OwnerAgentV2):
    version = 3

    def __init__(self, model: Any, registry: Any, memory: Any, book: Any, services: Services,
                 understand_model: Any = None, critic_model: Any = None, escalation_model: Any = None,
                 retention_days: float = 14.0, now: Callable[[], float] = time.time, critic: bool = True) -> None:
        super().__init__(model, registry, memory, book, services, fast_model=None, retention_days=retention_days,
                         now=now)
        self.writer = model
        self.understander = understand_model or model
        self.critic = critic_model if critic else None
        self.escalation = escalation_model

    # ------------------------------------------------------------------------------------------------------------
    def _handle(self, text: str, chat_id: str, who: Dict[str, Any], alert: Optional[Dict[str, Any]],
                threaded: bool, choice: Optional[Tuple[str, int]] = None) -> Optional[AgentReply]:
        started = time.monotonic()
        now = float(self._now())
        state: ChatState = self.memory.load(chat_id)
        if choice is not None:
            pending_now = state.pending if isinstance(state.pending, dict) else {}
            choices_now = pending_now.get("choices")
            if (pending_now.get("token") != choice[0] or not isinstance(choices_now, list)
                    or not 0 <= choice[1] < len(choices_now) or choices_now[choice[1]] != text):
                return None
        speaker = str(who.get("user_id") or "")
        try:
            settings = _object(self.services.read_settings()) if self.services.read_settings else {}
        except Exception:  # noqa: BLE001
            settings = {}
        lang = state.language_for(speaker, text, default=str(settings.get("owner_language") or "he"))
        day_receipt = _day_activity_words(text, alert, who)
        if day_receipt:
            # "תפסיק לעדכן על העובדים" / "תעדכן אותי על העובדים": today's activity threads (day_activity.py), as the
            # buttons under their message do. Code only: no model call, the short receipt is the answer.
            try:
                state.add_turn(speaker, text, day_receipt, [], [], now)
                self.memory.save(chat_id, state)
            except Exception as exc:  # noqa: BLE001
                log.warning("v3: the conversation was not saved: %s", exc)
            log.info("v3 turn %s: day activity follow from his words -> %r", chat_id, day_receipt)
            return AgentReply(text=day_receipt, lang=lang, tier="v3", answer=day_receipt)
        snapshot = self.registry.snapshot()
        ctx = ToolContext(turn_id=f"{chat_id}:{int(now * 1000)}", chat_id=chat_id, speaker=who, text=text, lang=lang,
                          mode=getattr(snapshot, "mode", "guard"), snapshot=snapshot, state=state,
                          services=self.services, book=self.book, threaded=threaded)
        if alert and alert.get("alert_id"):
            ctx.alert_event = alert
            ctx.alert_handle = state.add_handle("event", str(alert["alert_id"]), str(alert.get("camera") or ""),
                                                float(alert.get("ts") or 0), str(alert.get("summary") or ""))
            state.set_topic_event(ctx.alert_handle, now)
        cams = cx.Cameras.of(snapshot, lang)
        mem = MemoryView(self.services, state, snapshot, lang, now)
        called: List[str] = []
        usage: Dict[str, List[int]] = {}
        trace: List[str] = []

        def resolve(words: str) -> str:
            key = str(words or "").strip()
            if key.casefold() in cams.keys:
                return cams.keys[key.casefold()]
            found = resolve_camera(snapshot, key).camera if key else None
            return found or ""

        box = Toolbox(ctx, called, resolve)
        pending = state.pending if isinstance(state.pending, dict) else None
        state.pending = None
        und = self._pending_answer(pending, text, choice, now)
        answered = und is not None
        if und is None:
            und = self._understand(text, ctx, cams, mem, now, usage, trace)
            self._repair_earlier(und, ctx, cams, mem, now, usage, trace)
        turn = hd.Turn(ctx=ctx, mem=mem, cams=cams, text=text, now=now, alert=alert, und=und, called=called, box=box,
                       find_clip=lambda request, lines: self._find_clip(request, lines, usage, trace))

        merge_pause_resume(und)
        media_request(und, text)
        hd.photo_request(turn)
        try:
            arrival.answer(turn)       # "when did the truck come": the recorder's recording, not a watch
        except Exception as exc:  # noqa: BLE001
            log.warning("v3 arrival failed: %s", exc, exc_info=True)
            trace.append(f"arrival failed: {exc}")
        try:
            vehicles.bind(turn)        # "זה הרכב של X, תזכור את המספר שלו": the plate, in code (vehicles.py)
        except Exception as exc:  # noqa: BLE001
            log.warning("v3 car naming failed: %s", exc, exc_info=True)
            trace.append(f"car naming failed: {exc}")
        if historian.asks(turn) in ("media", "follow"):
            # a picture of the past, or words about the last answer: the journal, never a live picture or an apology
            self._history(turn, usage, trace)
        # ---- ACT ----
        for act in und.acts:
            fn = hd.HANDLERS.get(act.act)
            if fn is None:
                continue
            try:
                if answered and act.act == "person_mark":
                    fn(turn, act, until_words=text)
                else:
                    fn(turn, act)
            except Exception as exc:  # noqa: BLE001 - one handler's bug never ends the turn
                log.warning("v3 handler %s failed: %s", act.act, exc, exc_info=True)
                trace.append(f"handler {act.act} failed: {exc}")
        if und.has("question_history", "command") and not (alert or threaded) and turn.plan.final is None:
            story = self._day_story(ctx, text, snapshot, now, usage)
            if story:
                turn.plan.final = story
            elif story == "":
                turn.plan.done.append("נשלח הסרטון שביקש מהסיפור של היום.")
        if turn.plan.final is None and historian.asks(turn) == "question":
            self._history(turn, usage, trace)
        try:
            if turn.plan.final is None:
                hd.prefetch(turn)
        except Exception as exc:  # noqa: BLE001
            log.warning("v3 prefetch failed: %s", exc)
        if box.known_cars:
            turn.plan.notes.append(load("assistant_v3_note_known_cars.prompt"))   # name them (vehicles.known_cars)
        turn.plan.evidence.extend(box.evidence)

        # ---- WRITE + SUPERVISE ----
        reply = self._reply(turn, cams, mem, usage, trace)

        # ---- the turn ----
        buttons: Tuple[str, ...] = ()
        token = ""
        if turn.plan.ask:
            buttons = tuple(turn.plan.ask["choices"])
            token = uuid.uuid4().hex[:8]
            state.pending = {"question": turn.plan.ask["question"], "choices": list(buttons), "ts": now,
                             "kind": turn.plan.ask["kind"], "args": turn.plan.ask.get("args") or {}, "token": token,
                             "request": text, "speaker": speaker}
        undo = _undo_token(ctx)
        rows = tuple(known_rows(ctx.receipts, lang)) + tuple(turn.plan.rows) + _tag_undo_rows(ctx, lang)
        try:
            state.add_turn(speaker, text, reply, ctx.shown, [km.receipt_note(r, snapshot) for r in ctx.receipts],
                           now, notes=ctx.vision_notes)
            state.turns[-1]["v3"] = {"acts": [a.brief() for a in und.acts], "emotion": und.emotion,
                                     "supervisor": trace[-8:], "ms": int((time.monotonic() - started) * 1000),
                                     "usage": {k: v for k, v in usage.items()}}
            self.memory.save(chat_id, state)
        except Exception as exc:  # noqa: BLE001
            log.warning("v3: the conversation was not saved: %s", exc)
        log.info("v3 turn %s acts=%s tools=%s %.1fs trace=%s", ctx.turn_id, und.kinds(), called,
                 time.monotonic() - started, trace)
        after = list(ctx.after_reply) + [lambda: self._fold_summary(chat_id)]
        return AgentReply(text=reply, buttons=buttons, question_token=token if buttons else "", after=tuple(after),
                          lang=lang, receipts=tuple(ctx.receipts), tier="v3", guard_hits=len(trace),
                          usage={k: (v[0], v[1]) for k, v in usage.items()}, tools_called=tuple(called),
                          answer=reply, undo_token=undo, rows=rows)

    # ------------------------------------------------------------------------------------------------------------
    def _pending_answer(self, pending: Optional[Dict[str, Any]], text: str, choice: Optional[Tuple[str, int]],
                        now: float) -> Optional[Understanding]:
        """The answer to v3's own question ("עד איזו שעה?" [17:00] / typed "עד 6"): completes the act in code, no
        understanding call. None when the message is not an answer (he moved on: the question is dropped)."""
        if not pending or pending.get("kind") not in ("v3_mark", "v3_pause"):
            return None
        from .timeparse import parse_until  # noqa: PLC0415

        if parse_until(text, now) is None and not (choice is not None and pending.get("kind") == "v3_pause"):
            return None
        args = pending.get("args") or {}
        if pending["kind"] == "v3_mark":
            act = Act(act="person_mark", quote=str(args.get("quote") or ""), subject=str(args.get("who") or ""),
                      camera="house" if args.get("house") else str(args.get("camera") or ""),
                      event=str(args.get("handle") or ""), until_quote=text)
        else:
            words = {"שעה": "לשעה", "עד הערב": "עד 20:00", "עד מחר בבוקר": "עד 07:00"}.get(text, text)
            act = Act(act="command", command="pause", quote=text, until_quote=words,
                      camera=str(args.get("camera") or ""))
        return Understanding(acts=[act])

    def _repair_earlier(self, und: Understanding, ctx: ToolContext, cams: cx.Cameras, mem: MemoryView, now: float,
                        usage: Dict[str, List[int]], trace: List[str]) -> None:
        """A complaint or "what do you do with that?" right after a statement the assistant mishandled (it asked a
        wrong question or saved nothing, 2026-10-10 "זה הבית של השכן" -> "עד מתי?" -> "מה קשר?"): the owner's
        last statements of the live window that left no receipt are read again, and what they should have saved
        is done now. Only memory acts are taken from them."""
        if not und.has("complaint", "question_meta", "unclear"):
            # an "earlier" act re-does a mishandled statement; only a complaint or "what do you do with it" asks that
            und.acts = [a for a in und.acts if not (a.earlier and a.act in REPAIRABLE
                                                    and not quoted(a.quote, ctx.text))] or und.acts
        if any(a.act == "complaint" and a.issue == "irrelevant" for a in und.acts):
            # "מה הקשר העובדים?": the people he names are what he complains about, never a new memory of them
            und.acts = [a for a in und.acts if a.act not in ("person_mark", "activity_explain")]
        self._widen_on_complaint(und, ctx, now, trace)
        if not und.has("complaint", "unclear") or und.has(*REPAIRABLE):
            return
        if not any(a.act == "complaint" and a.quote and a.issue in REPAIR_ISSUES for a in und.acts) \
                and not und.has("unclear"):
            return                                     # "why do you repeat", "too many messages": nothing to redo
        turns = [t for t in ctx.state.turns if isinstance(t, dict) and t.get("kind") not in ("alert", "tag")
                 and now - float(t.get("ts") or 0) <= REPAIR_SEC and str(t.get("text") or "").strip()]
        for old in reversed(turns[-3:]):
            if old.get("receipts"):
                return                                 # the newest statement was handled: nothing to repair
            if "complaint" in [a.get("act") for a in (old.get("v3") or {}).get("acts", [])]:
                continue
            handles = [h for h in old.get("handles") or [] if (ctx.state.resolve(h) or {}).get("kind") == "event"]
            again = self._understand(str(old["text"]), ctx, cams, mem, now, usage, trace,
                                     reply_to=handles[0] if handles else "",
                                     note=f"(הודעה קודמת שלו מ-{cx.hhmm(old.get('ts'))} שלא טופלה כמו שצריך)")
            keep = [a for a in again.acts if a.act in REPAIRABLE]
            if keep:
                for a in keep:
                    a.earlier = True
                    a.repaired = True               # a repair never asks a question
                und.acts.extend(keep)
                trace.append(f"repaired earlier {cx.hhmm(old.get('ts'))}: {[a.act for a in keep]}")
                return

    def _widen_on_complaint(self, und: Understanding, ctx: ToolContext, now: float, trace: List[str]) -> None:
        """"I told you there are workers here!" right after an alert at a camera their mark does not cover
        (2026-10-09 09:45): the crew is widened to the house, with no question - the owner said it already."""
        if und.has("person_mark", "place_fact") or not any(
                a.act == "complaint" and a.issue not in ("repetition", "bad_wording") for a in und.acts):
            return
        book = getattr(self.services, "events", None)
        crews = [k for k in (km.live_marks(book, now) if book is not None else []) if hd._crew(str(k.get("text") or ""))]
        if not hd._crew(ctx.text):
            return
        if not crews:
            # "הם עובדים בחוץ, זה מה שאמרתי לך בבוקר" and nothing was ever saved (2026-10-07 12:56): kept for today
            m = re.search(r"\S*(?:עובד|פועל|קבלן|גנן|חשמלא)\S*(?:\s+\S+){0,3}", ctx.text)
            if m:
                und.acts.append(Act(act="person_mark", quote=m.group(0), subject=m.group(0), repaired=True))
                trace.append("restated people with no mark: kept for today")
            return
        events = sorted([e for e in (ctx.state.handles or {}).values() if isinstance(e, dict)
                         and e.get("kind") == "event" and 0 <= now - float(e.get("ts") or 0) <= 3600],
                        key=lambda e: float(e.get("ts") or 0))
        if not events:
            return
        cam = current_camera(ctx.snapshot, str(events[-1].get("camera") or "")) or ""
        if cam and not any(not k.get("camera") or str(k.get("camera")) == cam for k in crews):
            k = max(crews, key=lambda x: float(x.get("at") or 0))
            und.acts.append(Act(act="person_mark", quote=ctx.text[:120], subject=str(k.get("text") or ""),
                                camera="house", scope="house", earlier=True))
            trace.append(f"widened the crew on a complaint ({cam})")

    def _understand(self, text: str, ctx: ToolContext, cams: cx.Cameras, mem: MemoryView, now: float,
                    usage: Dict[str, List[int]], trace: List[str], reply_to: Optional[str] = None,
                    note: str = "") -> Understanding:
        state = ctx.state
        relevant = mem.relevant(text, [c for c in [ctx.alert_event and current_camera(ctx.snapshot, str(
            ctx.alert_event.get("camera") or ""))] if c], limit=4)
        body = cx.block(ctx.snapshot, cams, state, getattr(self.services, "events", None), now,
                        memory_lines=[r.line(ctx.snapshot, ctx.lang, now) for r in relevant],
                        message=text + ("\n" + note if note else ""),
                        reply_to=(ctx.alert_handle or "") if reply_to is None else reply_to, for_understanding=True,
                        open_question=str((state.pending or {}).get("question") or ""))
        messages = [{"role": "system", "content": prompts.UNDERSTAND}, {"role": "user", "content": body}]
        raw: Optional[Dict[str, Any]] = None
        for attempt in range(2):
            msg = self.understander.chat(messages, None, json_schema=SCHEMA, max_tokens=700)
            spent = usage.setdefault("understand", [0, 0])
            spent[0] += int(msg.usage[0] or 0)
            spent[1] += int(msg.usage[1] or 0)
            raw = parse_json(msg.content)
            if raw is not None:
                break
            trace.append(f"understand retry: {msg.error or 'no JSON'}")
        handles = list((state.handles or {}).keys())
        und = validate(raw or {}, text, cx.earlier_owner_words(state, now, text), cams.keys, handles)
        if raw is None:
            und.error = "no understanding"
        for a in und.acts:
            if a.dropped:
                trace.append(f"dropped {a.act}.{','.join(a.dropped)}")
        return und

    # ------------------------------------------------------------------------------------------------------------
    def _reply(self, turn: hd.Turn, cams: cx.Cameras, mem: MemoryView, usage: Dict[str, List[int]],
               trace: List[str]) -> str:
        und, plan, ctx = turn.und, turn.plan, turn.ctx
        if plan.final is not None:
            return sanitize(plan.final, cams.ids, ctx.lang)
        kinds = set(und.kinds())
        if kinds <= {"ack", "greeting"}:
            return random.choice(GREETING if "greeting" in kinds else ACK)
        simple = self._simple(turn)
        if simple:
            return simple
        if kinds <= {"complaint", "ack"} and not plan.done and all(
                a.issue == "repetition" for a in und.acts if a.act == "complaint"):
            return random.choice(STOP_REPEATING)          # owner, 2026-10-09: "צודק, לא אחזור על זה."
        last = cx.last_replies(ctx.state)
        cameras_in_play = [c for c in [turn.camera_of(a) for a in und.acts] if c]
        relevant = mem.relevant(turn.text, cameras_in_play, limit=3) if not und.has("question_memory") else \
            mem.relevant(turn.text, [], limit=6, include_types=("person_mark", "activity_rule", "place_fact",
                                                                  "camera_fact", "vehicle", "presence"))
        if und.has("question_memory"):
            # 2026-10-11 "מה המספר של הרכב של הבעלים": the records that share his words first, then the rest; what
            # is not there is said plainly ("not saved"), never answered from a clip.
            rest = [r for r in mem.records() if r.type != "preference" and r not in relevant]
            relevant = (relevant + rest)[:8]
            if _asks_one_thing(und):
                turn.plan.notes.append(load("assistant_v3_note_memory_missing.prompt"))
        memory_lines = [r.line(ctx.snapshot, ctx.lang, turn.now) for r in relevant]
        body = cx.block(ctx.snapshot, cams, ctx.state, getattr(self.services, "events", None), turn.now,
                        memory_lines=memory_lines, prefs=mem.prefs(), message=turn.text,
                        reply_to=ctx.alert_handle or "")
        tools_ok = bool(kinds & {"question_live", "question_history", "question_meta", "complaint", "chit_chat",
                                 "unclear", "question_memory"}) and not plan.ask
        budget = INVESTIGATE_BUDGET if (und.has("question_history") and _INVESTIGATE.search(turn.text)) else CHAT_BUDGET
        task = self._task(turn, last)
        system = prompts.WRITER + ("\n\n" + fill(prompts.TOOLS_NOTE, budget=budget[0]) if tools_ok else "")
        model, tier = self.writer, "write"
        if self._escalate(turn, trace):
            model, tier = self.escalation, "escalate"
        draft = self._write(model, system, body, task, tools_ok, budget, turn, usage, tier)
        if not draft.strip() and tier == "escalate":
            # 2026-10-11 10:13 and 10:14: the big model answered nothing twice and "צודק, סליחה." went out instead of
            # an answer. An empty escalation falls back to the writer, never to the template.
            log_intervention(trace, "escalation empty: the writer answers")
            model, tier = self.writer, "write"
            draft = self._write(model, system, body, task, tools_ok, budget, turn, usage, tier)
        evidence = "\n".join(plan.done + plan.evidence + turn.box.evidence)
        allowed = times_in(turn.text, body, evidence, *cx.earlier_owner_words(ctx.state, turn.now))
        claim_receipts = list(ctx.receipts) + [Receipt(id="v3", turn="v3", tool=t, status=DONE) for t in
                                               _backing(ctx.receipts, plan)]
        irrelevant = any(a.issue == "irrelevant" for a in und.acts)
        subjects = [r.text for r in mem.records() if r.type in ("person_mark", "activity_rule")
                    and (irrelevant or r not in relevant)]

        def check(text: str):
            return code_checks(text, lang=ctx.lang, last_replies=last, allowed_times=allowed, receipts=claim_receipts,
                               memory_subjects=subjects, owner_text=turn.text + " " + " ".join(
                                   cx.earlier_owner_words(ctx.state, turn.now)[-3:]),
                               may_ask=bool(plan.ask), act_kinds=list(kinds),
                               strict_memory=("irrelevant" if any(a.issue == "irrelevant" for a in und.acts) else
                                              "single" if kinds <= {"preference", "ack", "greeting"} else
                                              "pair" if not kinds & {"question_live", "question_history",
                                                                     "question_memory"} else ""), evidence_text=evidence + " ".join(memory_lines),
                               long_ok=plan.long_ok or (und.has("question_live") and len(turn.box.evidence) > 2)
                               or und.has("question_memory"))

        draft = sanitize(draft, cams.ids, ctx.lang)
        if und.has("question_live", "question_history"):
            draft = drop_echo(draft, turn.text)
        verdict = check(draft)
        fix = ""
        if not verdict.ok:
            fix = "הבעיה בטיוטה: " + " ".join(FIX_TEXT.get(c.name, c.name) + (f" ({c.detail})" if c.detail else "")
                                              for c in verdict.failed)
            log_intervention(trace, f"code: {verdict.reason()}")
        elif self.critic is not None and draft:
            fix = self._critique(turn, draft, evidence, last, usage, trace)
        if fix:
            second = sanitize(self._write(model, system, body, task + f"\n\nתקן את הטיוטה הקודמת: \"{draft}\"\n{fix}",
                                          False, budget, turn, usage, "rewrite"), cams.ids, ctx.lang)
            v2 = check(second)
            if v2.ok:
                draft = second
            else:
                log_intervention(trace, f"rewrite failed: {v2.reason()}")
                if not verdict.ok:
                    # Keep what is good: the sentences of either draft that pass on their own; else the template.
                    kept = salvage(second, check) or salvage(draft, check)
                    if kept:
                        draft = kept
                        log_intervention(trace, "salvaged the passing sentences")
                    else:
                        draft = self._template(turn)
                        log_intervention(trace, "template sent")
        if plan.ask and "?" not in draft:
            draft = (draft.rstrip() + " " + plan.ask["question"]).strip()
        return draft or self._template(turn)

    def _simple(self, turn: hd.Turn) -> str:
        """Templates first (Rasa, Alexa): a lone command or verdict whose receipt says it all gets the owner's own
        short line, never a generated paragraph ("סגור, שקט עד 22:00.")."""
        acts, ctx = turn.und.acts, turn.ctx
        done = [r for r in ctx.receipts if r.status == DONE]
        if len(acts) != 1 or turn.plan.ask:
            return ""
        a = acts[0]
        if a.act == "command" and a.command == "pause" and done:
            d = done[0].detail or {}
            cam = str(d.get("camera") or "")
            return f"סגור, {turn.name(cam) + ' בשקט' if cam else 'שקט'} עד {d.get('until')}."
        if a.act == "command" and a.command == "resume" and done:
            return "סגור, ההתראות חזרו."
        if a.act == "preference" and a.command == "alias" and any(r.tool == "set_alias" for r in done):
            return f"סגור, מעכשיו זו '{a.value}'."
        if a.act == "alert_feedback" and turn.plan.done:
            return random.choice(("👍 סגרתי.", "👍"))
        if a.act == "person_mark" and any(r.tool == "owner_sighting" for r in done) and turn.plan.done:
            return " ".join(turn.plan.done)           # "רשמתי: מנסור החשמלאי היה פה אתמול והיום ..." (handlers.told_presence)
        return ""

    def _task(self, turn: hd.Turn, last: Sequence[str]) -> str:
        und, plan = turn.und, turn.plan
        lines = ["מה הבנתי מההודעה (לשימוש פנימי): " + json.dumps(public_acts(und, turn.cams), ensure_ascii=False)
                 + f" · רגש: {und.emotion}"]
        about_event = turn.ctx.alert_handle or any(a.event for a in und.acts if a.act in (
            "question_history", "complaint", "alert_feedback", "activity_explain", "place_fact", "person_mark"))
        handle, entry = turn.event_of(next((a for a in und.acts if a.event), None)) if about_event and not \
            und.has("command") else ("", {})
        if entry:
            lines.append(f"ההתראה שמדברים עליה: {cx.hhmm(entry.get('ts'))} ב{turn.cams.name(turn.camera_now(str(entry.get('camera') or '')))}"
                         f" — {cx.clip(entry.get('observation') or entry.get('summary'), 200)}")
        if plan.done:
            lines.append("מה עשיתי בתור הזה (עובדות שאפשר לומר):\n" + "\n".join(f"- {d}" for d in plan.done))
        if und.has("question_memory") and not _asks_one_thing(und):
            plan.notes.append("הוא שאל מה אתה זוכר: תן את כל הפריטים מ'זיכרון רלוונטי', כל אחד בביטוי קצר, בלי "
                              "מזהים ובלי לדלג על אף אחד.")
        if plan.notes:
            lines.append("הנחיה לתור הזה:\n" + "\n".join(f"- {d}" for d in plan.notes))
        else:
            lines.append("(פנימי: בתור הזה לא בוצעה שום פעולה - אל תטען שעשית משהו, ואל תכתוב שלא עשית.)")
        ev = plan.evidence or []
        if ev:
            lines.append("ראיות שבדקתי עכשיו:\n" + "\n".join(f"- {e}" for e in ev))
        if plan.ask:
            lines.append(f"ASK: סיים בשאלה האחת הזאת בדיוק: {plan.ask['question']} (יש כפתורים: "
                         f"{' / '.join(plan.ask['choices'])})")
        if last:
            lines.append("התשובות האחרונות שלך (אל תחזור עליהן):\n" + "\n".join(f"- {cx.clip(x, 200)}" for x in last))
        for act in und.acts:
            if act.act == "complaint":
                lines.append("הוא מתלונן. " + COMPLAINT_HINTS.get(act.issue or "other", COMPLAINT_HINTS["other"])
                             + (" מה שתיקנת בתור הזה מופיע למעלה תחת 'מה עשיתי'; אל תמציא פעולה אחרת."
                                if plan.done else " אל תטען שתיקנת, מחקת או שינית משהו."))
                break
        lines.append("כתוב עכשיו רק את ההודעה לבעל הבית, בעברית, משפט או שניים.")
        return "\n\n".join(lines)

    def _write(self, model: Any, system: str, body: str, task: str, tools_ok: bool, budget: Tuple[int, float],
               turn: hd.Turn, usage: Dict[str, List[int]], tier: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": body + "\n\n" + task}]
        spent = usage.setdefault(tier, [0, 0])
        if tools_ok:
            return loop(model, messages, turn.box, budget, spent)
        msg = model.chat(messages, None, max_tokens=400)
        spent[0] += int(msg.usage[0] or 0)
        spent[1] += int(msg.usage[1] or 0)
        if msg.error:
            log.warning("v3 writer failed: %s", msg.error)
        return (msg.content or "").strip()

    def _critique(self, turn: hd.Turn, draft: str, evidence: str, last: Sequence[str], usage: Dict[str, List[int]],
                  trace: List[str]) -> str:
        if turn.plan.ask:
            evidence += f"\nTHE PLAN REQUIRES THIS ONE QUESTION (it is correct to ask it): {turn.plan.ask['question']}"
        msg = self.critic.chat(critic_messages(prompts.CRITIC, turn.text, public_acts(turn.und, turn.cams), last,
                                               evidence, draft), None, json_schema=CRITIC_SCHEMA, max_tokens=200)
        spent = usage.setdefault("critic", [0, 0])
        spent[0] += int(msg.usage[0] or 0)
        spent[1] += int(msg.usage[1] or 0)
        got = parse_json(msg.content) or {}
        if got.get("verdict") == "rewrite" and str(got.get("fix") or "").strip():
            log_intervention(trace, f"critic: {got.get('problem')} -> {got.get('fix')}")
            note = "הערת הבודק: " + str(got.get("problem") or "") + ". " + str(got.get("fix"))
            return sanitize(note, list(turn.cams.ids), turn.ctx.lang)
        return ""

    def _history(self, turn: hd.Turn, usage: Dict[str, List[int]], trace: List[str]) -> bool:
        """A question about the past, or a past picture, from the whole journal (historian.py)."""
        evidence, notes = list(turn.plan.evidence), list(turn.plan.notes)
        done = False
        try:
            # what he told about the person, and the plate reader's sightings of a car he named, as evidence
            hd.known_car_history(turn, told=hd.told_presence_evidence(turn), days=90)
            done = historian.answer(turn, self.writer, self.writer, usage, trace)
        except Exception as exc:  # noqa: BLE001 - the writer still answers
            log.warning("v3 history failed: %s", exc, exc_info=True)
            trace.append(f"history failed: {exc}")
        if not done:                               # the writer collects its own, for its own window
            turn.plan.evidence, turn.plan.notes = evidence, notes
        return done

    def _find_clip(self, request: str, lines: List[str], usage: Dict[str, List[int]],
                   trace: List[str]) -> Tuple[bool, int]:
        """(he described what he wants to see, the number of the clip that shows it or -1), by the cheap model over
        the journal's clip lines (handlers.find_described_clip). The journal's words are English and his Hebrew, so
        no keyword search finds "הילד שנפל" (2026-10-20, embeddings out of credit)."""
        msg = self.understander.chat([{"role": "system", "content": load("assistant_v3_find_clip.system_prompt")},
                                      {"role": "user", "content": request + "\n\nהסרטונים:\n" + "\n".join(lines)}],
                                     None, json_schema=FIND_CLIP_SCHEMA, max_tokens=60)
        spent = usage.setdefault("find_clip", [0, 0])
        spent[0] += int(msg.usage[0] or 0)
        spent[1] += int(msg.usage[1] or 0)
        got = parse_json(msg.content) or {}
        if msg.error or "described" not in got:
            trace.append(f"clip search: no answer ({msg.error or 'no JSON'})")
            raise RuntimeError("no answer")
        try:
            index = int(got.get("index", -1))
        except (TypeError, ValueError):
            index = -1
        return bool(got.get("described")), index

    def _escalate(self, turn: hd.Turn, trace: List[str]) -> bool:
        """The bigger model, by code only: an angry complaint right after another complaint (the repair failed), at
        most ESCALATIONS_PER_DAY a day."""
        if self.escalation is None or not turn.und.has("complaint") or turn.und.emotion != "angry":
            return False
        prev = [t for t in turn.state.turns if isinstance(t, dict) and t.get("kind") != "alert"][-1:]
        if not prev or "complaint" not in [a.get("act") for a in (prev[0].get("v3") or {}).get("acts", [])]:
            return False
        day = dt.datetime.fromtimestamp(turn.now).strftime("%Y-%m-%d")
        used = str(turn.state.prefs.get("v3_escalations") or "")
        n = int(used.split(":")[1]) if used.startswith(day + ":") else 0
        if n >= ESCALATIONS_PER_DAY:
            return False
        turn.state.prefs["v3_escalations"] = f"{day}:{n + 1}"
        log_intervention(trace, "escalated to the big model")
        return True

    def _template(self, turn: hd.Turn) -> str:
        """The safe Hebrew reply built from what the turn did and saw (never English, never empty)."""
        plan = turn.plan
        if plan.ask:
            return plan.ask["question"]
        if turn.und.kinds() == ["preference"]:
            return "סגור, ככה מעכשיו."
        if plan.done:
            return " ".join(re.sub(r"\s*\([^)]*\)", "", d) for d in plan.done[:2])
        if plan.evidence:
            first = re.sub(r"^מבט חי עכשיו ב", "", plan.evidence[0])
            if len(re.findall(r"[A-Za-z]{3,}", first)) > 2:
                return "בדקתי עכשיו, התמונה למעלה."
            return "בדקתי: " + first
        if turn.und.has("complaint"):
            return "צודק, סליחה."
        if turn.und.has("question_live", "question_history", "question_memory", "question_meta"):
            return "לא הצלחתי לבדוק את זה עכשיו, אנסה שוב בעוד רגע."
        return "👍"

    # ------------------------------------------------------------------------------------------------------------
    def _fold_summary(self, chat_id: str) -> None:
        """After the reply: when more than 16 turns of today are older than the live window, fold them into a
        rolling summary (decisions, corrections, promises) with the cheap model. Never raises."""
        try:
            with self._lock:
                state = self.memory.load(chat_id)
                now = float(self._now())
                upto = float(state.prefs.get("v3_summary_upto") or 0)
                older = [t for t in state.turns if isinstance(t, dict) and t.get("kind") != "alert"
                         and upto < float(t.get("ts") or 0) and now - float(t.get("ts") or 0) > cx.WINDOW_SEC
                         and now - float(t.get("ts") or 0) <= cx.DAY_SEC]
                if len(older) < 16:
                    return
                lines = [f"[{cx.hhmm(t.get('ts'))}] בעל הבית: {cx.clip(t.get('text'), 200)} | אתה: "
                         f"{cx.clip(t.get('reply'), 120)}" for t in older]
                prior = str(state.prefs.get("v3_summary") or "")
            msg = self.understander.chat([
                {"role": "system", "content": prompts.SUMMARY},
                {"role": "user", "content": (f"סיכום קודם:\n{prior}\n\n" if prior else "") + "\n".join(lines)}],
                None, max_tokens=300)
            if msg.error or not (msg.content or "").strip():
                return
            with self._lock:
                state = self.memory.load(chat_id)
                state.prefs["v3_summary"] = msg.content.strip()[:1200]
                state.prefs["v3_summary_upto"] = max(float(t.get("ts") or 0) for t in older)
                self.memory.save(chat_id, state)
        except Exception as exc:  # noqa: BLE001
            log.warning("v3 summary not folded: %s", exc)


def _day_activity_words(text: str, alert: Optional[Dict[str, Any]], who: Dict[str, Any]) -> str:
    """The receipt when his words start or stop today's day activity updates (day_activity.DayActivity.owner_words),
    else "". Never raises."""
    try:
        from .. import day_activity  # noqa: PLC0415

        store = day_activity.current()
        if store is None:
            return ""
        return store.owner_words(text, alert, by=str(who.get("name") or "owner")) or ""
    except Exception as exc:  # noqa: BLE001 - the turn goes on as usual
        log.warning("v3: day activity words not read: %s", exc)
        return ""


FIND_CLIP_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["described", "index"],
                    "properties": {"described": {"type": "boolean"}, "index": {"type": "integer"}}}
_VIDEO_WORD = re.compile(r"סרטון|סירטון|סרטונים|וידאו|וידיאו|קליפ|הקלטה|\bvideo\b|\bclip\b", re.IGNORECASE)
_NO_VIDEO = re.compile(r"(?<![א-ת])(?:לא צריך|לא רוצה|בלי|אל תשלח|די עם|מספיק עם|תפסיק)(?:\s+\S+){0,2}\s+"
                       r"ה?(?:סרטון|סרטונים|וידאו)")
_PHOTO_TOO = re.compile(r"(?<![א-ת])(?:ו?גם|ו)(?:\s+\S+){0,2}\s+(?:תמונה|תמונות)(?![א-ת])")


def media_request(und: Understanding, text: str) -> None:
    """What he asks to be SENT, fixed in code (2026-10-20 08:57-09:02):

    - a complaint that carries a video request ("לא הבאת לי סרטון של נפילת הילד", "מבקש את הסרטון") gets the
      video act it implies - it was answered with an apology and nothing sent, six times;
    - a message that asks for a video is never answered with a live photo: "הרי הבאת לי תמונה ... למה אתה לא
      מביא לי את הסרטון" was read as send_photo four times. A photo act stays only when he asks for a photo too
      ("וגם תמונה")."""
    if und.has("preference"):
        return                                     # how to answer from now on, not a clip to send now
    wants_video = bool(_VIDEO_WORD.search(text or "")) and not _NO_VIDEO.search(text or "")
    if not wants_video:
        return
    commands = [a for a in und.acts if a.act == "command" and a.command in ("send_photo", "send_video")]
    if not _PHOTO_TOO.search(text or ""):
        for a in commands:
            if a.command == "send_photo":
                a.command = "send_video"
    video = [a for a in und.acts if a.act == "command" and a.command == "send_video"]
    for extra in video[1:]:
        und.acts.remove(extra)
    if video:
        return
    asked = next((a for a in und.acts if a.act == "complaint" and a.command == "send_video"), None)
    request = re.search(r"(?<![א-ת])(?:מבקש|ביקשתי|תביא|הבא|תשלח|שלח|תראה|הראה|אפשר)(?![א-ת])", text or "")
    if asked is not None or request or (und.has("complaint") and re.search(
            r"(?<![א-ת])(?:הבאת|שלחת|אין|לא)(?![א-ת])", text or "")):
        src = asked or next((a for a in und.acts if a.act in ("complaint", "command")), None) or Act(act="command")
        und.acts.append(Act(act="command", command="send_video", quote=(text or "")[:120], subject=src.subject,
                            camera=src.camera, event=src.event))


def merge_pause_resume(und: Understanding) -> None:
    """"תכבה עד היום בלילה ותדליק שוב ב-12": one pause until midnight, not a pause and a resume now."""
    pause = next((a for a in und.acts if a.act == "command" and a.command in ("pause", "camera_off")), None)
    resume = next((a for a in und.acts if a.act == "command" and a.command in ("resume", "camera_on")
                   and a.until_quote), None)
    if pause is not None and resume is not None:
        if not pause.until_quote or "בלילה" in resume.until_quote:
            pause.until_quote = resume.until_quote
        und.acts.remove(resume)


def drop_echo(reply: str, owner_text: str) -> str:
    """"יש מישהו בחוץ? כן, בפרגולה..." -> "כן, בפרגולה...": his own question repeated before the answer goes."""
    m = re.match(r"\s*([^.!?\n]{2,80}\?)\s*", reply or "")
    if m and len(reply) > m.end() + 5:
        from .supervisor import similar  # noqa: PLC0415

        from .acts import norm  # noqa: PLC0415

        if norm(m.group(1)) in norm(owner_text) or similar(m.group(1), owner_text) >= 0.7:
            return reply[m.end():].strip()
    return reply


def salvage(text: str, check: Callable[[str], Any]) -> str:
    """The sentences of *text* that pass the checks on their own (a stray invented time or a recited memory
    sentence goes, the answer stays). "" when none is left."""
    parts = [p.strip() for p in re.findall(r"[^.!?\n]+[.!?]?", text or "") if p.strip()]
    kept = [p for p in parts if len(p.split()) >= 2 and check(p).ok]
    out = " ".join(kept).strip()
    return out if out and check(out).ok else ""


_REMEMBER_ALL = re.compile(r"מה (?:אתה )?זוכר|מה שמור|מה (?:יש )?בזיכרון|what do you remember", re.IGNORECASE)


def _asks_one_thing(und: Understanding) -> bool:
    """A memory question about ONE thing ("מה מספר הרכב שלי?"), not "what do you remember?" (that one lists all)."""
    act = und.first("question_memory")
    return bool(act and act.subject and not _REMEMBER_ALL.search(act.quote or ""))


def public_acts(und: Understanding, cams: cx.Cameras) -> List[Dict[str, Any]]:
    """The acts as the writer and the critic read them: camera NAMES, no internal ids."""
    out = []
    for a in und.acts:
        d = a.brief()
        d.pop("dropped", None)
        d.pop("repaired", None)
        if d.get("camera"):
            d["camera"] = "כל הבית" if d["camera"] == "house" else cams.name(d["camera"])
        d.pop("event", None)
        out.append(d)
    return out


def _backing(receipts: Sequence[Any], plan: hd.Plan) -> List[str]:
    """Receipts that back a claim word in v3's own terms: any memory write this turn (a mark, a place or camera
    fact, an activity rule, a preference) backs "רשמתי / שמרתי / הבנתי ש... השכן / זוכר"."""
    tools = {r.tool for r in receipts if getattr(r, "status", "") in (DONE, REQUESTED)}
    if "retag_clip" in tools and not tools & {"mark_known", "camera_fact", "activity"}:
        return ["record_verdict"]                     # "עדכנתי את התיוג" is backed by the tag's receipt
    memory = bool(tools & {"mark_known", "camera_fact", "activity", "known_vehicle", "owner_sighting"}) or any(
        d.startswith("מעכשיו:") for d in plan.done)
    return ["mark_known", "camera_fact", "house_expect"] if memory else []
