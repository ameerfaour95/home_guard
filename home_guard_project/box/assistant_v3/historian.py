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

The events an answer was about are kept (``ChatState.prefs[FOUND]``), so what he writes next is about them (2026-12-04
11:21: "bring me videos of it", "all of them", "I meant in the past" got another day's clip, then live video, then an
apology). A complaint about such an answer is the same request again. Every answer is sent with its clip, as he asked.

A past request never gets a live picture. A failed step of a question returns False and the assistant goes on as before.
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

FOUND = "found"                # ChatState.prefs: what the last answer about the past was about (flat strings)
FOLLOW_SEC = 30 * 60.0         # this long after it, his next words may be about the same events
WRONG_WATCH_SEC = 10 * 60.0
DIRECT_LINES = 160             # this many journal lines go straight to the answer; more are picked first
CHUNK_LINES = 250
MAX_CHUNKS = 10
MAX_PICKED = 60
MAX_MEDIA = 2                  # clips with one answer ...
MAX_ALL = 8                    # ... and when he asks for all of them
MAX_FOUND = 40
TOLD_LINES = 40
WEEKDAYS = ("שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת", "ראשון")

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "past": {"type": "boolean"}, "want": {"type": "string", "enum": ["answer", "photo", "video"]},
        "which": {"type": "array", "items": {"type": "integer"}}, "all": {"type": "boolean"},
        "cameras": {"type": "array", "items": {"type": "string"}},
        "from_day": {"type": "string"}, "to_day": {"type": "string"},
        "from_hour": {"type": "integer"}, "to_hour": {"type": "integer"}, "looking_for": {"type": "string"},
        "words": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
    },
    "required": ["past", "want", "which", "all", "cameras", "from_day", "to_day", "from_hour", "to_hour", "looking_for", "words"],
    "additionalProperties": False,
}
PICK_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "integer"}}},
               "required": ["lines"], "additionalProperties": False}
# "lines" first: the model writes its fields in this order, so it picks the events before it writes about them
# (2026-12-04, the same question twice: "today at 06:42", then "I found none").
ANSWER_SCHEMA = {"type": "object",
                 "properties": {"lines": {"type": "array", "items": {"type": "integer"}}, "answer": {"type": "string"}},
                 "required": ["lines", "answer"], "additionalProperties": False}

# Words that make a photo or video request one about the past (the planner has the last word).
_PAST_WORDS = re.compile(r"(?<![א-ת])(?:ש?ב?ה?(?:יום|ימים|שבוע|שבועות|חודש|חודשים)|אתמול|שלשום|תאריך|פעם|אי פעם|"
                         r"ש?נרא(?:ה|ת|תה|ו|ית)|ש?עבד(?:ו|ה)?|ש?היה|ש?היו|ש?היתה|ש?הייתה|ש?הגיע(?:ה|ו)?|ש?נכנס(?:ה|ו)?|"
                         r"אחרון|אחרונה|אחרונים|קודם|בבוקר|בלילה|בערב)(?![א-ת])|\d{1,2}[./]\d{1,2}")
_DATE = re.compile(r"(?<![\d.:])([0-3]?\d)[./]([01]?\d)(?:[./](?:20)?\d\d)?(?![\d:])")
_CLOCK = re.compile(r"(?<![\d:.])([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_LIVE = re.compile(r"(?<![א-ת])(?:עכשיו|כרגע|לייב|בזמן אמת|חי|חיה)(?![א-ת])|\b(?:live|now)\b", re.IGNORECASE)
# Words that ask to be told LATER; a "watch" without any of them is put to the planner first ("תן לי מתי הוא יצא").
_LATER = re.compile(r"(?<![א-ת])(?:ו?כש\S+|ברגע|אם|מעכשיו|ו?(?:ת|ל)?(?:ודיע|עדכן|דווח|זכיר|תריע)\S*|ת(?:ודיע|עדכן|דווח|זכיר|תריע)\S*|"
                    r"עדכון|דיווח|התראה|בפעם הבאה)(?![א-ת])|\b(?:when|if|notify|alert)\b", re.IGNORECASE)
_PHOTO_WORD = re.compile(r"תמונה|תמונות|צילום|(?:photo|picture)", re.IGNORECASE)
_CLIP_WORD = re.compile(r"סרטו|סירטו|וידאו|וידיאו|קליפ|video", re.IGNORECASE)
_ALL_WORD = re.compile(r"(?<![א-ת])(?:כולם|כולן|הכל|הכול|כל)(?![א-ת])|סרטונים|סירטונים|תמונות|\ball\b")
_NONE = re.compile(r"^(?:צודק[,.]?\s+)?(?:לא[,.]\s+)?(?:לא (?:ראיתי|מצאתי|נראתה|נראה|נראו|הייתה|היתה|היה|היו)|אין)(?![א-ת])")
_AGAIN = re.compile(r"(?<![א-ת])(?:שוב|עוד פעם|מחדש)(?![א-ת])")
_FOLLOW_ACTS = ("complaint", "unclear", "question_meta", "chit_chat", "alert_feedback")
_KEEP = ("ack", "greeting", "complaint", "chit_chat", "unclear", "question_history", "question_memory", "question_meta",
         "question_live")


def found(t: Any) -> Dict[str, Any]:
    """What the last answer about the past was about, while it is fresh: ``{"asked", "events", "sent"}``, else {}."""
    raw = t.state.prefs.get(FOUND)
    if not isinstance(raw, dict) or not 0 <= t.now - float(raw.get("ts") or 0) <= FOLLOW_SEC:
        return {}
    return {"asked": str(raw.get("asked") or ""), "events": [x for x in str(raw.get("events") or "").split(",") if x],
            "sent": [x for x in str(raw.get("sent") or "").split(",") if x]}


def _remember(t: Any, asked: str, events: Sequence[str], sent: Sequence[str]) -> None:
    t.state.prefs[FOUND] = {"ts": float(t.now), "asked": asked[:200], "events": ",".join(list(events)[:MAX_FOUND]),
                            "sent": ",".join(list(dict.fromkeys(sent))[-MAX_FOUND:])}


def _watch_before(t: Any) -> float:
    """When his last message, minutes ago, was read as "tell me when": its time, else 0."""
    last = next((x for x in reversed(t.state.turns or []) if isinstance(x, dict) and x.get("kind") != "alert"), {})
    acts = [a.get("act") for a in (last.get("v3") or {}).get("acts") or [] if isinstance(a, dict)]
    ts = float(last.get("ts") or 0)
    return ts if "watch_request" in acts and 0 <= t.now - ts <= WRONG_WATCH_SEC else 0.0


def _alert_since(t: Any) -> bool:
    """An alert was sent after the last answer about the past."""
    said = float((t.state.prefs.get(FOUND) or {}).get("ts") or 0) if found(t) else 0.0
    return any(isinstance(x, dict) and x.get("kind") == "alert" and float(x.get("ts") or 0) > said
               for x in (t.state.turns or [])[-6:]) if said else False


def last_clip(t: Any) -> Dict[str, Any]:
    """The past event whose clip he was last shown, when what he writes now can be about it: "זה הבן שלי"."""
    sent = found(t).get("sent") or []
    if t.alert or not sent or _alert_since(t):
        return {}
    r = next((r for r in journal(t) if str(r["event_id"]) == sent[-1]), {})
    return r if r and t.now - float(r.get("end") or r.get("start") or 0) > 2 * 3600 else {}


def _sends(a: Any) -> bool:
    return a.act == "command" and a.command in ("send_photo", "send_video")


def asks(t: Any) -> str:
    """"media" for a photo / video of the past, "question" for a question about it, "follow" for words that may be
    about the last answer (or a "when" read as a watch), "" when none. The planner has the last word."""
    follow = bool(found(t) or _watch_before(t)) and not t.alert
    talk_moved = _alert_since(t)                    # an alert went out since: a verdict or "look again" is about that
    if any(a.look_again for a in t.und.acts) and (talk_moved or not follow):
        return ""
    if any(_sends(a) for a in t.und.acts):
        if _PAST_WORDS.search(t.text) or past_photo.asks_past(t.text):
            return "media"
        # "before you managed, now you don't": the "now" of a complaint asks for nothing live
        return "media" if follow and (t.und.has("complaint") or not _LIVE.search(t.text)) else ""
    if t.alert or t.ctx.threaded:
        return ""                                   # a reply to an alert is about that alert
    if t.und.has("question_history"):
        return "question"
    if t.und.has("watch_request"):
        return "" if _LATER.search(t.text) else "follow"
    if any(a.act == "complaint" and a.issue in ("repetition", "too_many_alerts") for a in t.und.acts):
        return ""                                   # "you repeat yourself" is not answered with the same again
    if t.und.has("alert_feedback") and talk_moved:
        return ""
    return "follow" if follow and t.und.has(*_FOLLOW_ACTS) else ""


_WORD = re.compile(r"[a-z]{3,}")
_PLAIN = frozenset("the and with who that was were from for his her their man men woman person people someone near into "
                   "main entrance camera owner when last time".split())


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
    for x in (t.state.turns or [])[-5:]:
        if isinstance(x, dict) and x.get("kind") == "alert":
            about = t.state.resolve((x.get("handles") or [""])[0]) or {}
            rows.append(f"{dt.datetime.fromtimestamp(float(x.get('ts') or 0)):%H:%M} (an alert was sent to him: "
                        f"{t.name(camera_key(t, str(about.get('camera') or '')))}, {str(about.get('summary') or '')[:100]})")
        elif isinstance(x, dict) and str(x.get("text") or "").strip():
            at = dt.datetime.fromtimestamp(float(x.get("ts") or 0))
            live = [h for h in x.get("handles") or [] if (t.state.resolve(h) or {}).get("kind") in ("photo", "clip")]
            rows.append(f"{at.day}.{at.month} {at:%H:%M} he: {str(x['text'])[:200]}\n  you: {str(x.get('reply') or '')[:200]}"
                        + (" (with a live picture or video)" if live else ""))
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


def vocabulary(rows: Sequence[Dict[str, Any]]) -> str:
    """The words the descriptions use, most frequent first: the planner picks its search words from what is there."""
    count: Counter = Counter()
    for r in rows:
        count.update({w for o in r.get("observations") or [] for w in _WORD.findall(str((o or {}).get("summary") or "").lower())})
    return " ".join(w for w, n in count.most_common(600) if n >= 2 and w not in _PLAIN)


# What the describing machine calls one thing: a search word of a row brings the row.
_NAMES = [row.split() for row in (
    "hat cap beanie headscarf scarf headwear bandana hijab kerchief veil head",
    "jug bottle container canister bucket jar tank gallon jerrycan",
    "bag backpack sack suitcase purse package parcel box carton bags",
    "child children kid kids boy boys girl girls toddler baby infant",
    "truck van pickup lorry", "stick pole rod pipe", "jacket coat sweater hoodie")]


def by_words(rows: Sequence[Dict[str, Any]], words: Any) -> List[int]:
    """The events with one description that has a word of every group (the planner's English words for what he looks for),
    newest last. The model that reads the lines misses some, and others each time (2026-12-04: 3, 6, 8 or 9 of them)."""
    groups = [{str(w).strip().lower() for w in g if str(w).strip()} for g in words or [] if isinstance(g, list)]
    groups = [[re.escape(w) for w in sorted(g.union(*(row for row in _NAMES if g & set(row))))] for g in groups]
    tests = [re.compile(r"\b(?:" + "|".join(g) + ")") for g in groups if g]
    if not tests:
        return []
    return [i for i, r in enumerate(rows) if any(all(x.search(str((o or {}).get("summary") or "").lower()) for x in tests)
                                                 for o in r.get("observations") or [])][-MAX_PICKED:]


def names_it(t: Any, text: str, r: Dict[str, Any]) -> bool:
    """The answer names an hour inside this event (and its date, unless it is today's or yesterday's)."""
    start = float(r.get("start") or 0)
    end = max(start, float(r.get("end") or start))
    at, now = dt.datetime.fromtimestamp(start), dt.datetime.fromtimestamp(t.now)
    days = {(int(d), int(m)) for d, m in _DATE.findall(text)}
    if (at.day, at.month) not in days and at.date() < now.date() - dt.timedelta(days=1):
        return False
    said = [at.replace(hour=int(h), minute=int(m), second=0).timestamp() for h, m in _CLOCK.findall(text)]
    return any(start - 60 < x <= end for x in said)


def say_today(text: str, now: float) -> str:
    """"ב-4.12 ב-06:42" on 4.12 is "היום ב-06:42" (and the day before "אתמול")."""
    today = dt.datetime.fromtimestamp(now).date()
    for day, word in ((today, "היום"), (today - dt.timedelta(days=1), "אתמול")):
        date = re.compile(r"(?<![\d.:א-ת])(ו?[מל]?)(?:ב?[-־])?0?%d\.0?%d(?![\d.])" % (day.day, day.month))
        text = date.sub(lambda m, w=word: m.group(1) + w, text)
        text = text.replace(f"{word}, {word}", word).replace(f"{word} {word}", word)
    at = dt.datetime.fromtimestamp(now)
    return re.sub(r"היום(?= ב[-־]?([01]?\d|2[0-3]):([0-5]\d))",
                  lambda m: "אתמול" if (int(m.group(1)), int(m.group(2))) > (at.hour, at.minute) else "היום", text)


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


def _shown_by(r: Dict[str, Any], looking_for: str) -> Dict[str, Any]:
    """The moment of the event that shows what he asked for: the description sharing the most words with it (both are
    English), of equal ones the one with the most people. An event has several clips, and only one may show it."""
    wanted = {w.rstrip("s") for w in _WORD.findall(looking_for.lower())} - _PLAIN

    def score(o: Dict[str, Any]) -> Tuple[int, int]:
        said = {w.rstrip("s") for w in _WORD.findall(str(o.get("summary") or "").lower())}
        return len(wanted & said), int(o.get("people") or 0)

    return max((o for o in r.get("observations") or [] if isinstance(o, dict)), key=score, default={})


def _send(t: Any, r: Dict[str, Any], want: str, looking_for: str = "") -> str:
    """Send the event's clip or a still of it, captioned place · date · time: "video" | "photo" | "" (nothing kept)."""
    svc = t.ctx.services
    cam, start = camera_key(t, str(r.get("camera") or "")), float(r.get("start") or t.now)
    best = _shown_by(r, looking_for)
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
def _gave_up(t: Any, trace: List[str], why: str) -> bool:
    """A photo or clip of the past could not be looked for: said, and nothing live is sent in its place."""
    trace.append(f"history: {why}")
    t.und.acts = [a for a in t.und.acts if not _sends(a)]
    t.plan.final = "לא הצלחתי לחפש בהקלטות עכשיו. תבקש שוב בעוד דקה."
    return True


def _cancel_watch(t: Any, said: float) -> bool:
    """The watch opened from a question about the past ("הכוונה בעבר", 2026-12-04 11:25) is closed."""
    store = getattr(t.ctx.services, "watches", None)
    if store is None:
        from .. import watches  # noqa: PLC0415

        store = watches.current()
    if store is None:
        return False
    rows = [r for r in store.active(str(t.ctx.chat_id)) if float(r.get("created") or 0) >= said - 60]
    return any([store.cancel(r["id"]) for r in rows])


def answer(t: Any, planner: Any, writer: Any, usage: Dict[str, List[int]], trace: List[str]) -> bool:
    """Answer a question about the past (or send the past picture) from the whole journal. True: ``plan.final`` is the
    reply. False: it is not such a question, or a step failed, and nothing was sent."""
    kind = asks(t)
    if not kind or t.plan.final is not None:
        return False
    now = dt.datetime.fromtimestamp(t.now)
    rows = journal(t)
    if not rows:
        return False
    last = found(t)
    ids = {str(r["event_id"]): r for r in rows}
    earlier = sorted((ids[i] for i in last.get("events") or [] if i in ids), key=lambda r: -float(r.get("start") or 0))
    sent_before = set(last.get("sent") or [])

    def line(r: Dict[str, Any]) -> str:
        return event_line(t, r) + (" | (its clip was already sent)" if str(r["event_id"]) in sent_before else "")

    context = (f"Now: {now:%Y-%m-%d} {WEEKDAYS[now.weekday()]} {now:%H:%M}\n\nPlaces:\n{places(t)}\n\nLast messages:\n"
               f"{_talk(t)}\n\n" + (f"What your last search found ({last.get('asked')}):\n" +
                                    ("\n".join(f"[{i}] {line(r)}" for i, r in enumerate(earlier[:20], 1)) or "(nothing)") + "\n\n" if last else "")
               + f"Words the descriptions use: {vocabulary(rows)}\n\nHis message: {t.text}")
    plan = _ask(planner, load("assistant_v3_historian_plan.system_prompt"), context, PLAN_SCHEMA, usage, "history_plan")
    if not plan or not plan.get("past"):
        trace.append("history: not about the past" if plan else "history: no plan")
        return False
    want = plan.get("want") if plan.get("want") in ("photo", "video") else "answer"
    if want == "photo" and (_CLIP_WORD.search(t.text) or not _PHOTO_WORD.search(t.text)):
        want = "video"                              # a video is the better proof; a photo only when he says photo
    every = bool(plan.get("all")) and want != "answer" and bool(_ALL_WORD.search(t.text))    # "show me" is not all 24
    which = [i for i in dict.fromkeys(plan.get("which") or []) if isinstance(i, int) and 1 <= i <= len(earlier)]
    same = bool(which)
    exact = same and len(which) < min(20, len(earlier))     # "the last one": that one, also when he has it already
    looking_for = (last.get("asked") if same else "") or str(plan.get("looking_for") or "")
    if str(plan.get("to_day") or "9999") < f"{dt.datetime.fromtimestamp(float(rows[0].get('start') or 0)):%Y-%m-%d}":
        plan.update(from_day="", to_day="")         # before the journal began: the planner got the year wrong
    pool = [earlier[i - 1] for i in which] if exact else earlier if same else select(t, rows, plan)
    if want != "answer":                            # only what can still be shown, when anything can
        kept = media_kept(t)
        pool = [r for r in pool if has_media(r, kept)] or pool
    if want != "answer" and not same and t.und.has("complaint", "alert_feedback"):
        rejected = [r for r in pool if str(r["event_id"]) in sent_before]       # he said those were wrong
        pool = [r for r in pool if str(r["event_id"]) not in sent_before]
    else:
        rejected = []
    if same and every and len(pool) > 1 and not _AGAIN.search(t.text) and not t.und.has("complaint") and \
            all(str(r["event_id"]) in sent_before for r in pool):
        trace.append("history: he has them all")
        t.und.acts = [a for a in t.und.acts if not _sends(a)]
        t.plan.final = f"כבר שלחתי לך את כולם, {len(pool)} בסך הכול."
        return True
    total = len(pool)
    if same and want != "answer":                   # exactly these go out: the ones he has not seen yet, newest first
        if not exact:
            pool = [r for r in pool if str(r["event_id"]) not in sent_before] or pool
        total = len(pool)
        pool = sorted(pool, key=lambda r: float(r.get("start") or 0))[-(MAX_ALL if every else MAX_MEDIA):]
    lines = [line(r) for r in pool]
    chosen = list(range(len(pool)))
    if len(pool) > DIRECT_LINES:
        got = _pick(planner, looking_for, t.text, lines, usage)
        if got is None:
            return _gave_up(t, trace, "no pick") if want != "answer" else False
        chosen = sorted(set(got) | set(by_words(pool, plan.get("words"))))
    trace.append(f"history: {len(rows)} events, {len(pool)} in range, {len(chosen)} read; {want}{' same' if same else ''}"
                 f"{' all' if every else ''} {plan.get('cameras')} {plan.get('from_day')}..{plan.get('to_day')}: "
                 f"{looking_for} {json.dumps(plan.get('words') or [])[:160]}")
    began = dt.datetime.fromtimestamp(float(rows[0].get("start") or t.now))
    days = Counter()
    for i in chosen:
        days[lines[i].split(" ", 1)[0]] += 1
    complained = t.und.has("complaint") and not t.text.strip().endswith("?")     # "any proof?" is no complaint
    cars = car_sightings(t, rows) + named_cars(t)
    newest = sorted(chosen, key=lambda i: -float(pool[i].get("start") or 0))
    memory = [r.line(t.snapshot, t.ctx.lang, t.now) for r in t.mem.records() if r.type != "preference"]
    body = "\n\n".join([
        f"Now: {now.day}.{now.month}.{now.year} {WEEKDAYS[now.weekday()]} {now:%H:%M}. The journal starts {began.day}.{began.month}.",
        "What he told you (facts):\n" + ("\n".join(memory[:40]) or "(none)"),
        "His earlier messages (what he told you):\n" + ("\n".join(told_lines(t)) or "(none)"),
        "Other evidence:\n" + ("\n".join(cars + t.plan.evidence) or "(none)"),
        f"Journal lines that fit, the newest first ({len(chosen)}; events per day: " + ", ".join(f"{d}×{n}" for d, n in days.items()) + "):\n"
        + ("\n".join(f"[{i}] {lines[i]}" for i in newest) or "(no line fits)"),
        "Last messages:\n" + _talk(t),
        f"He wants: {'all the ' + want + 's' if every else want}. Looking for: {looking_for}. He complained: "
        f"{'yes' if complained else 'no'}. "
        + ("The clips he got were wrong, and they are not in these lines. No other line shows it: say you found no other clip. "
           if rejected else "")
        + ("The clips of exactly these lines are being sent to him with your answer: say what they show. " if same and want != "answer"
           else "") + f"His message: {t.text}"])
    system = load("assistant_v3_historian_answer.system_prompt")
    got = _ask(writer, system, body, ANSWER_SCHEMA, usage, "history_answer", 700)
    if not got or not str(got.get("answer") or "").strip():
        return _gave_up(t, trace, "no answer") if want != "answer" else False
    if rejected and not got.get("lines"):
        got = {"lines": [], "answer": ("צודק, " if complained else "") + "לא מצאתי סרטון אחר שמתאים."}
    elif not got.get("lines") and not same:
        # "Was anyone here at night?" was answered "no one since 8.10" over 71 events with people (replay, 2026-12-04):
        # a "none" is checked against the events that have his words (people, when he asks about anyone)
        named = bool(plan.get("words"))
        fits = [i for i in by_words(pool, plan.get("words")) if i in set(chosen)] if named else \
            [i for i in chosen if int(pool[i].get("people_max") or 0) > 0]
        if fits:
            trace.append(f"history: a \"none\" checked again against {len(fits)} events")
            again = _ask(writer, system, f"{body}\n\nYou chose no line, but these may show it: {fits[-40:]}. Read them again.",
                         ANSWER_SCHEMA, usage, "history_answer", 700)
            got = again if again and str(again.get("answer") or "").strip() else got
            if not got.get("lines") and not named:
                return _gave_up(t, trace, "none, with people in the events") if want != "answer" else False
    text = " ".join(str(got["answer"]).split())
    if got.get("lines") and _NONE.search(text):
        # "I did not see a woman with a red hat" went out with the clip of her (replay of his chat, 2026-12-04)
        trace.append("history: a \"none\" with lines, asked again")
        again = _ask(writer, system, f"{body}\n\nYou chose the lines {got['lines'][:20]} and yet answered: {text}\nThe machine names "
                     "one thing in many ways. If a line shows what he describes, answer when, in his words, from that line. If no "
                     "line does, lines is [].", ANSWER_SCHEMA, usage, "history_answer", 700)
        if again and str(again.get("answer") or "").strip():
            got, text = again, " ".join(str(again["answer"]).split())
        if got.get("lines") and _NONE.search(text):
            got = {**got, "lines": []}              # it says none twice: no clip goes with it
    bad = ungrounded(text, body)
    if bad or re.search(r"[A-Za-z]{3,}", text):
        why = f"not in the lines: {', '.join(bad)}" if bad else "it has English words"
        trace.append(f"history answer rewritten ({why})")
        again = _ask(writer, system, f"{body}\n\nYour answer was: {text}\nFix it: {why}.", ANSWER_SCHEMA, usage,
                     "history_answer", 700)
        if not again or ungrounded(str(again.get("answer") or ""), body):
            return _gave_up(t, trace, "the answer kept an invented time") if want != "answer" else False
        got, text = again, " ".join(str(again.get("answer") or "").split())

    # ---- the proof: the clips of what the answer is about ----
    if not any(names_it(t, text, pool[i]) for i in chosen) and \
            set(_CLOCK.findall(text)) & set(_CLOCK.findall("\n".join(cars))):
        # "Mansour was here on 15.10 at 09:17" is from his car: the proof is the event of that time, or nothing
        at = [r for r in rows if names_it(t, text, r)]
        at.sort(key=lambda r: not any(t.name(camera_key(t, str(r.get("camera") or ""))) in c and
                                      set(_CLOCK.findall(text)) & set(_CLOCK.findall(c)) for c in cars))
        pool, chosen, got = at[:1], list(range(len(at[:1]))), {**got, "lines": list(range(len(at[:1])))}
    allowed = set(chosen)
    about = [i for i in dict.fromkeys(got.get("lines") or []) if isinstance(i, int) and i in allowed]
    named = [i for i in chosen if names_it(t, text, pool[i])]
    named.sort(key=lambda i: -float(pool[i].get("start") or 0))
    about.sort(key=lambda i: -float(pool[i].get("start") or 0))
    about = list(dict.fromkeys(named + about))
    new = [i for i in about if str(pool[i]["event_id"]) not in sent_before]
    if same and want != "answer":
        show = chosen
    elif want == "answer":                          # the clips of what the answer says, once each
        top = (named or about)[:MAX_MEDIA]
        show = [i for i in top if i in new]
    else:
        show = sorted(new or about, key=lambda i: float(pool[i].get("start") or 0))[-MAX_ALL:] if every else (new or about)[:MAX_MEDIA]
        total = len(new or about)
    show = sorted(show, key=lambda i: float(pool[i].get("start") or 0))
    if every and len(show) > 3 and len(_CLOCK.findall(text)) > 3:
        ends = [dt.datetime.fromtimestamp(float(pool[i].get("start") or 0)) for i in (show[0], show[-1])]
        text = f"אלה {len(show)} הפעמים, מ-{ends[0].day}.{ends[0].month} עד {ends[1].day}.{ends[1].month}."
    text = say_today(text, t.now)
    if not complained:
        text = re.sub(r"^צודק[,.]?\s+", "", text)
    if about and not same:                          # "what is happening there now?" is about that place
        t.state.set_topic_camera(camera_key(t, str(pool[about[0]].get("camera") or "")), "", t.now)
    sent = {i: _send(t, pool[i], "photo" if want == "photo" else "video", looking_for) for i in show}
    if show and not any(sent.values()):
        text += " ההקלטה מאז כבר לא שמורה."
    elif want == "video" and "photo" in sent.values() and "video" not in sent.values():
        text += " הסרטון כבר לא שמור, אז שלחתי תמונה."
    if every and total > len(show):
        text += f" שלחתי את {len(show)} האחרונים מתוך {total}."
    shown = [str(pool[i]["event_id"]) for i, how in sent.items() if how]
    _remember(t, looking_for, last["events"] if same else [str(pool[i]["event_id"]) for i in about],
              [*(x for x in last.get("sent") or [] if x not in shown), *shown])        # the last one shown is the last
    watched = _watch_before(t)
    if watched and _cancel_watch(t, watched):
        text += " ביטלתי את העדכון העתידי שפתחתי בטעות."
    # the request is done here: no live picture after it, and no watch for what already happened
    # ("that is no courier" after a courier was found is about the answer, no verdict on an alert)
    t.und.acts = [a for a in t.und.acts if not _sends(a) and not (kind == "follow" and a.act in ("watch_request",
                                                                                               "alert_feedback"))]
    others = [a for a in t.und.acts if a.act not in _KEEP]
    if others:                                      # he also told or asked for something else: the writer says both
        t.plan.evidence.append(f"מהיומן: {text}")
        t.plan.notes.append(load("assistant_v3_note_history.prompt"))
        return True
    t.plan.final = text
    return True
