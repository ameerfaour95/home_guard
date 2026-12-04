"""Questions about the past, answered from the whole journal in one short sentence (owner, 2026-12-04).

2026-12-03 he asked four things the box had seen and got four bad answers: "the date and a picture of people working on
the pergola" got a child walking by, "search the last months" got "I have no record of earlier months", and "a picture
of the last 30 days with a man at the chickens" got a live picture of another camera. The assistant read twelve hours of
the journal and a search's top three; the journal holds every event of the last 90 days.

Three steps, each small and cheap:
1. a planner says what to search: places, days, hours, photo / video / answer (no answer from it);
2. code filters the journal (event_memory's records and the events still going on); a long list is read by the cheap
   model, which returns line numbers only;
3. one model writes the answer from those lines, what he told the assistant before, and the cars he named. Code checks
   that every hour and date in it is in the lines; a photo or clip of the line it chose goes out with its date.

A past request never gets a live picture. A failed step returns False and the assistant goes on as before.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import logging
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ...prompts import load
from ..brain.receipts import DONE
from . import past_photo
from .llm import parse_json

log = logging.getLogger("box.assistant_v3.historian")

RECENT_SEC = 12 * 3600.0       # a question about this last while is the writer's: it has the chat's alerts at hand
DIRECT_LINES = 160             # this many journal lines go straight to the answer; more are picked first
CHUNK_LINES = 500
MAX_CHUNKS = 10
MAX_PICKED = 60
MAX_MEDIA = 2
TOLD_LINES = 40
WEEKDAYS = ("שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת", "ראשון")

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "past": {"type": "boolean"}, "want": {"type": "string", "enum": ["answer", "photo", "video"]},
        "cameras": {"type": "array", "items": {"type": "string"}},
        "from_day": {"type": "string"}, "to_day": {"type": "string"},
        "from_hour": {"type": "integer"}, "to_hour": {"type": "integer"}, "looking_for": {"type": "string"},
    },
    "required": ["past", "want", "cameras", "from_day", "to_day", "from_hour", "to_hour", "looking_for"],
    "additionalProperties": False,
}
PICK_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "integer"}}},
               "required": ["lines"], "additionalProperties": False}
ANSWER_SCHEMA = {"type": "object",
                 "properties": {"answer": {"type": "string"}, "show": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["answer", "show"], "additionalProperties": False}

# Words that make a photo or video request one about the past (the planner has the last word).
_PAST_WORDS = re.compile(r"(?<![א-ת])(?:ש?ב?ה?(?:יום|ימים|שבוע|שבועות|חודש|חודשים)|אתמול|שלשום|תאריך|פעם|אי פעם|"
                         r"ש?נרא(?:ה|ת|תה|ו|ית)|ש?עבד(?:ו|ה)?|ש?היה|ש?היו|ש?היתה|ש?הייתה|ש?הגיע(?:ה|ו)?|ש?נכנס(?:ה|ו)?|"
                         r"אחרון|אחרונה|אחרונים|קודם|בבוקר|בלילה|בערב)(?![א-ת])|\d{1,2}[./]\d{1,2}")
_DATE = re.compile(r"(?<![\d.:])([0-3]?\d)[./]([01]?\d)(?:[./](?:20)?\d\d)?(?![\d:])")
_CLOCK = re.compile(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_KEEP = ("ack", "greeting", "complaint", "chit_chat", "unclear", "question_history", "question_memory", "question_meta",
         "question_live")


def asks(t: Any) -> str:
    """"media" for a photo / video of the past, "question" for a question about it, "" when neither."""
    if any(a.look_again for a in t.und.acts):
        return ""
    media = any(a.act == "command" and a.command in ("send_photo", "send_video") for a in t.und.acts)
    if media:
        return "media" if _PAST_WORDS.search(t.text) or past_photo.asks_past(t.text) else ""
    if t.alert or t.ctx.threaded:
        return ""                                   # a reply to an alert is about that alert
    return "question" if t.und.has("question_history") else ""


# ---------- the journal ----------
def journal(t: Any) -> List[Dict[str, Any]]:
    """Every event the box remembers, oldest first, the ones still going on included."""
    from ..brain.tools import _memory  # noqa: PLC0415

    memory = _memory(t.ctx)
    if memory is None:
        return []
    rows = list(memory.records())
    book = getattr(t.ctx.services, "events", None)
    if book is not None:
        rows += [memory.live_record(s) for s in book.recent(t.now - 86400.0, "") if not s.get("closed")]
    seen: Set[str] = set()
    out = []
    for r in sorted(rows, key=lambda r: float(r.get("start") or 0)):
        if r.get("event_id") and r["event_id"] not in seen and float(r.get("start") or 0) <= t.now:
            seen.add(r["event_id"])
            out.append(r)
    return out


def camera_key(t: Any, raw: str) -> str:
    """The event's camera as a camera of today. An event from before a site rename (ameer_week_0_1_ch3) is the camera
    with the same channel when the house has exactly one."""
    now = t.camera_now(raw)
    names = [c.name for c in t.snapshot.cameras]
    if now in names:
        return now
    m = re.search(r"(ch\d+)$", str(raw or ""))
    hits = [n for n in names if m and n.endswith("_" + m.group(1))]
    return hits[0] if len(hits) == 1 else now


def event_line(t: Any, r: Dict[str, Any]) -> str:
    start = dt.datetime.fromtimestamp(float(r.get("start") or 0))
    end = float(r.get("end") or 0)
    span = f"{start:%H:%M}" + (f"-{dt.datetime.fromtimestamp(end):%H:%M}" if end - start.timestamp() >= 300 else "")
    said: List[str] = []
    for o in r.get("observations") or []:
        text = " ".join(str((o or {}).get("summary") or "").split())
        if text and text not in said:
            said.append(text)
    if len(said) > 3:
        said = [said[0], said[len(said) // 2], said[-1]]
    named = [str(e.get("owner_label")) for e in r.get("entities") or [] if isinstance(e, dict) and e.get("owner_label")]
    people = int(r.get("people_max") or 0)
    parts = [f"{start.day}.{start.month} {WEEKDAYS[start.weekday()]} {span}", t.name(camera_key(t, str(r.get("camera") or ""))),
             f"{people}p" if people else "no people", " / ".join(s[:170] for s in said)]
    if named:
        parts.append("known: " + ", ".join(dict.fromkeys(named)))
    return " | ".join(parts)


def _day(text: str) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(str(text or "")[:10])
    except ValueError:
        return None


def select(t: Any, rows: Sequence[Dict[str, Any]], plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The journal events the plan's places, days and hours allow."""
    cams = {t.cams.keys.get(str(c).casefold()) for c in plan.get("cameras") or []} - {None, "", "house"}
    first, last = _day(plan.get("from_day")), _day(plan.get("to_day"))
    lo, hi = int(plan.get("from_hour", -1)), int(plan.get("to_hour", -1))
    out = []
    for r in rows:
        at = dt.datetime.fromtimestamp(float(r.get("start") or 0))
        if (first and at.date() < first) or (last and at.date() > last):
            continue
        if cams and camera_key(t, str(r.get("camera") or "")) not in cams:
            continue
        if 0 <= lo <= 24 and 0 <= hi <= 24 and lo != hi and not (lo <= at.hour < hi if lo < hi else
                                                                 at.hour >= lo or at.hour < hi):
            continue
        out.append(r)
    return out


# ---------- what he told before ----------
def told_lines(t: Any) -> List[str]:
    """His own messages from the chat feed (dated), newest last: "זה מנסור החשמלאי" is how the box knows who."""
    from .. import paths  # noqa: PLC0415
    from ..chat_feed import FEED_NAME  # noqa: PLC0415

    path = os.path.join(getattr(t.ctx.services, "logs_dir", "") or paths.logs_dir(), FEED_NAME)
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    x = json.loads(line)
                except ValueError:
                    continue
                text = " ".join(str(x.get("text") or "").split())
                if x.get("who") == "owner" and x.get("kind") == "message" and text and float(x.get("ts") or 0) < t.now - 5:
                    at = dt.datetime.fromtimestamp(float(x["ts"]))
                    rows.append(f"{at.day}.{at.month} {at:%H:%M}: {text[:160]}")
    except OSError:
        return []
    return rows[-TOLD_LINES:]


def named_cars(t: Any) -> List[str]:
    """When and where each car he named was standing as he named it (2026-12-03: "when was Mansour the electrician here"
    had no answer, while he had named Mansour's car on a clip of 15 October)."""
    from ..known_vehicles import for_services  # noqa: PLC0415

    store = for_services(t.ctx.services)
    out = []
    for car in (store.all() if store is not None else []):
        ts = past_photo._alert_ts(str(car.get("source") or ""))
        if ts:
            at = dt.datetime.fromtimestamp(ts)
            out.append(f"{car.get('label')}: the car stood at {t.name(camera_key(t, str(car.get('camera') or '')))} on "
                       f"{at.day}.{at.month} at {at:%H:%M} (he told you then whose car it is, so its owner was here)")
    return out


def car_sightings(t: Any, rows: Sequence[Dict[str, Any]]) -> List[str]:
    """The last time each named car was recognised. The journal knows it was seen, never whether it came or left
    (2026-12-04: an arrival was told as "the last time I saw it leaving")."""
    last: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        for e in r.get("entities") or []:
            if isinstance(e, dict) and e.get("kind") == "vehicle" and e.get("owner_label"):
                name = str(e["owner_label"])
                if name not in last or float(r.get("start") or 0) > float(last[name].get("start") or 0):
                    last[name] = r
    out = []
    for name, r in last.items():
        at = dt.datetime.fromtimestamp(float(r.get("start") or 0))
        out.append(f"{name}: last recognised on {at.day}.{at.month} at {at:%H:%M}, at "
                   f"{t.name(camera_key(t, str(r.get('camera') or '')))} (seen; came or left is not known)")
    return out


def _talk(t: Any) -> str:
    rows = []
    for x in (t.state.turns or [])[-4:]:
        if isinstance(x, dict) and x.get("kind") != "alert" and str(x.get("text") or "").strip():
            at = dt.datetime.fromtimestamp(float(x.get("ts") or 0))
            rows.append(f"{at.day}.{at.month} {at:%H:%M} he: {str(x['text'])[:200]}\n  you: {str(x.get('reply') or '')[:200]}")
    return "\n".join(rows) or "(none)"


def places(t: Any) -> str:
    facts = t.mem.records()
    rows = []
    for key, cam in t.cams.keys.items():
        if not re.fullmatch(r"cam\d+", key):
            continue
        known = [r.text for r in facts if cam in r.cameras and r.type in ("place_fact", "camera_fact", "activity_rule")]
        state = t.snapshot.camera(cam)
        names = list(dict.fromkeys([t.name(cam)] + [a for a in (getattr(state, "aliases", ()) or ()) if not re.search(r"_ch\d+$", str(a))]))
        rows.append(f"{key}: {', '.join(names)}" + (f" ({'; '.join(known[:6])})" if known else ""))
    return "\n".join(rows)


# ---------- the models ----------
def _ask(model: Any, system: str, user: str, schema: Dict[str, Any], usage: Dict[str, List[int]], tier: str,
         max_tokens: int = 400) -> Optional[Dict[str, Any]]:
    for _ in range(2):
        msg = model.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], None,
                         json_schema=schema, max_tokens=max_tokens)
        spent = usage.setdefault(tier, [0, 0])
        spent[0] += int(msg.usage[0] or 0)
        spent[1] += int(msg.usage[1] or 0)
        got = parse_json(msg.content)
        if got is not None:
            return got
    log.warning("historian: no %s answer (%s)", tier, msg.error or "no JSON")
    return None


def _pick(model: Any, looking_for: str, request: str, lines: List[str], usage: Dict[str, List[int]]) -> Optional[List[int]]:
    """The line numbers that could be it (None when no model answered)."""
    numbered = [f"[{i}] {x}" for i, x in enumerate(lines)]
    chunks = [numbered[i:i + CHUNK_LINES] for i in range(0, len(numbered), CHUNK_LINES)][-MAX_CHUNKS:]
    head = f"He is looking for: {looking_for}\nHis words: {request}\n\n"
    system = load("assistant_v3_historian_pick.system_prompt")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(lambda c: _ask(model, system, head + "\n".join(c), PICK_SCHEMA, usage, "history_pick", 400),
                            chunks))
    if all(g is None for g in got):
        return None
    picked = []
    each = max(8, MAX_PICKED // max(1, len(chunks)))
    for g in got:
        picked += [i for i in (g or {}).get("lines") or [] if isinstance(i, int) and 0 <= i < len(lines)][:each]
    return sorted(set(picked))


def ungrounded(answer: str, evidence: str) -> List[str]:
    """Hours and dates of *answer* that *evidence* does not have."""
    hours = {f"{int(h)}:{m}" for h, m in _CLOCK.findall(evidence)}
    days = {(int(d), int(m)) for d, m in _DATE.findall(evidence)}
    bad = [f"{h}:{m}" for h, m in _CLOCK.findall(answer) if f"{int(h)}:{m}" not in hours]
    return bad + [f"{d}.{m}" for d, m in _DATE.findall(answer) if (int(d), int(m)) not in days]


def when_text(ts: float, now: float) -> str:
    at, today = dt.datetime.fromtimestamp(ts), dt.datetime.fromtimestamp(now).date()
    day = {0: "היום", 1: "אתמול"}.get((today - at.date()).days, f"{at.day}.{at.month}")
    return f"{day} ב-{at:%H:%M}"


# ---------- the picture ----------
def media_kept(t: Any) -> Set[str]:
    """The alert ids whose record (and clip) the box still has."""
    out: Set[str] = set()
    for root in t.ctx.services.roots():
        for _, _, files in os.walk(os.path.join(root, "meta")):
            out.update(f[:-len(".meta.json")] for f in files if f.endswith(".meta.json"))
    return out


def has_media(r: Dict[str, Any], kept: Set[str]) -> bool:
    return os.path.isfile(str(r.get("keyframe") or "")) or bool(kept & set(r.get("alert_ids") or []))


def _send(t: Any, r: Dict[str, Any], want: str) -> str:
    """Send the event's clip or a still of it, captioned place · date · time: "video" | "photo" | "" (nothing kept)."""
    svc = t.ctx.services
    cam, start = camera_key(t, str(r.get("camera") or "")), float(r.get("start") or t.now)
    at = dt.datetime.fromtimestamp(start)
    best = max((o for o in r.get("observations") or [] if isinstance(o, dict)),
               key=lambda o: int(o.get("people") or 0), default={})
    if want == "video":
        for alert_id in sorted((a for a in r.get("alert_ids") or [] if a),
                               key=lambda a: abs(past_photo._alert_ts(a) - float(best.get("ts") or start))):
            root, meta = past_photo._meta(svc.roots(), alert_id)
            clip = os.path.join(root, str(meta.get("clip_path") or "").replace("\\", os.sep)) if meta else ""
            if meta.get("clip_path") and os.path.isfile(clip):
                shown = dt.datetime.fromtimestamp(past_photo._alert_ts(alert_id) or start)
                got = svc.deliver.video(t.ctx.chat_id, clip, caption=f"{t.name(cam)} · {shown.day}.{shown.month} · {shown:%H:%M}")
                if got.get("ok"):
                    _note(t, "video", cam, alert_id, got)
                    return "video"
    path, shown_ts = past_photo.still_of(r, float(best.get("ts") or start), svc.roots(), svc.work_dir)
    if not path:
        return ""
    at = dt.datetime.fromtimestamp(shown_ts or start)
    got = svc.deliver.photo(t.ctx.chat_id, path, caption=f"{t.name(cam)} · {at.day}.{at.month} · {at:%H:%M}")
    if not got.get("ok"):
        return ""
    handle = t.state.add_handle("photo", path, cam, shown_ts or start)
    t.state.note_observation(handle, str(best.get("summary") or "")[:300])
    _note(t, "photo", cam, handle, got)
    return "photo"


def _note(t: Any, kind: str, camera: str, target: str, got: Dict[str, Any]) -> None:
    from ..brain.tools import _issue  # noqa: PLC0415

    t.called.append("send_media")
    _issue(t.ctx, "send_media", DONE, target, {"kind": kind, "camera": camera, "message_id": got.get("message_id")}, "")


# ---------- the turn ----------
def answer(t: Any, planner: Any, writer: Any, usage: Dict[str, List[int]], trace: List[str]) -> bool:
    """Answer a question about the past (or send the past picture) from the whole journal. True: ``plan.final`` is the
    reply. False: it is not such a question, or a step failed, and nothing was sent."""
    kind = asks(t)
    if not kind or t.plan.final is not None:
        return False
    now = dt.datetime.fromtimestamp(t.now)
    context = (f"Now: {now:%Y-%m-%d} {WEEKDAYS[now.weekday()]} {now:%H:%M}\n\nPlaces:\n{places(t)}\n\nLast messages:\n"
               f"{_talk(t)}\n\nHis message: {t.text}")
    plan = _ask(planner, load("assistant_v3_historian_plan.system_prompt"), context, PLAN_SCHEMA, usage, "history_plan")
    if not plan or not plan.get("past"):
        return False
    want = plan.get("want") if plan.get("want") in ("photo", "video") else "answer"
    first = _day(plan.get("from_day"))
    if want == "answer" and first and dt.datetime.combine(first, dt.time()).timestamp() > t.now - RECENT_SEC - 86400 \
            and first == now.date():
        return False                                # today: the writer, with the chat's alerts and the day's events
    rows = journal(t)
    if not rows:
        return False
    pool = select(t, rows, plan)
    if want != "answer":                            # only what can still be shown, when anything can
        kept = media_kept(t)
        pool = [r for r in pool if has_media(r, kept)] or pool
    lines = [event_line(t, r) for r in pool]
    chosen = list(range(len(pool)))
    if len(pool) > DIRECT_LINES:
        got = _pick(planner, str(plan.get("looking_for") or ""), t.text, lines, usage)
        if got is None:
            return False
        chosen = got
    trace.append(f"history: {len(rows)} events, {len(pool)} in range, {len(chosen)} read; {want} "
                 f"{plan.get('cameras')} {plan.get('from_day')}..{plan.get('to_day')}: {plan.get('looking_for')}")
    began = dt.datetime.fromtimestamp(float(rows[0].get("start") or t.now))
    days = Counter()
    for i in chosen:
        days[lines[i].split(" ", 1)[0]] += 1
    memory = [r.line(t.snapshot, t.ctx.lang, t.now) for r in t.mem.records() if r.type != "preference"]
    body = "\n\n".join([
        f"Now: {now.day}.{now.month}.{now.year} {WEEKDAYS[now.weekday()]} {now:%H:%M}. The journal starts {began.day}.{began.month}.",
        "What he told you (facts):\n" + ("\n".join(memory[:40]) or "(none)"),
        "His earlier messages (what he told you):\n" + ("\n".join(told_lines(t)) or "(none)"),
        "Other evidence:\n" + ("\n".join(car_sightings(t, rows) + named_cars(t) + t.plan.evidence) or "(none)"),
        f"Journal lines that fit ({len(chosen)}; events per day: " + ", ".join(f"{d}×{n}" for d, n in days.items()) + "):\n"
        + ("\n".join(f"[{i}] {lines[i]}" for i in chosen) or "(no line fits)"),
        "Last messages:\n" + _talk(t),
        f"He wants: {want}. His message: {t.text}"])
    system = load("assistant_v3_historian_answer.system_prompt")
    got = _ask(writer, system, body, ANSWER_SCHEMA, usage, "history_answer", 500)
    if not got or not str(got.get("answer") or "").strip():
        return False
    text = " ".join(str(got["answer"]).split())
    bad = ungrounded(text, body)
    if bad or re.search(r"[A-Za-z]{3,}", text):
        why = f"not in the lines: {', '.join(bad)}" if bad else "it has English words"
        trace.append(f"history answer rewritten ({why})")
        again = _ask(writer, system, f"{body}\n\nYour answer was: {text}\nFix it: {why}.", ANSWER_SCHEMA, usage,
                     "history_answer", 500)
        if not again or ungrounded(str(again.get("answer") or ""), body):
            return False
        got, text = again, " ".join(str(again.get("answer") or "").split())
    if want != "answer":
        show = [i for i in got.get("show") or [] if isinstance(i, int) and i in set(chosen)][:MAX_MEDIA]
        sent = [_send(t, pool[i], want) for i in show]
        if show and not any(sent):
            text += " התמונה מאז כבר לא שמורה."
        elif want == "video" and "photo" in sent and "video" not in sent:
            text += " הסרטון כבר לא שמור, אז שלחתי תמונה."
        # the request is done here: no live picture after it
        t.und.acts = [a for a in t.und.acts if not (a.act == "command" and a.command in ("send_photo", "send_video"))]
    others = [a for a in t.und.acts if a.act not in _KEEP]
    if others:                                      # he also told or asked for something else: the writer says both
        t.plan.evidence.append(f"מהיומן: {text}")
        t.plan.notes.append(load("assistant_v3_note_history.prompt"))
        return True
    t.plan.final = text
    return True
