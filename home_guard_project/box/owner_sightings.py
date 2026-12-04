"""Who the owner TOLD the box was here, and when: "מנסור החשמלאי היה פה ביומיים האחרונים" (owner, 2026-10-20 10:54).

That sentence is about the past. The known marks (events.EventBook known.json) are about the future - who will be
here, so no alert goes out on them until an hour - and a statement of the past had nowhere to go: it was asked "עד
איזו שעה הם עובדים?" and nothing was kept. The same evening "was Mansour here today / yesterday / on 19.10?" was
answered three times "no visual identification", and two days later the owner: "it didn't remember, even though it
alerted on it and we talked about it". This store is what "he was here" means now: one record per statement, in the
owner's words, with the days he said and the alert(s) it was about. It never changes an alert; the assistant reads it
first when he asks about that person (assistant_v3/handlers.told_presence_evidence).

``<events dir>/owner_sightings.json`` (beside known.json and known_vehicles.json), a JSON list of::

    {"id", "who" (his words: "מנסור החשמלאי"), "words" (his whole sentence), "verb" ("היה" / "היו" / "הייתה"),
     "first_day", "last_day" ("YYYY-MM-DD"), "events" ([{"alert_id", "camera", "start", "end"}]), "said_at", "by",
     "removed_at" (0: live)}

- Kept ``KEEP_DAYS`` (90) after the last day he spoke of: owner rule 2026-10-22, the journal's text with his words
  attached is kept 90 days (video clips 30; his facts about people, cars, places and the house until he changes them).
- Found by name: the content words of the question against the record's ``who`` (a crude Hebrew stem, prefix letters
  off), never by a model, never by a pronoun alone.
- Writes are atomic (temp file, fsync, replace) under a lock, like known_vehicles.json; a broken file reads as empty
  and is kept as ``.broken``. Undo removes a record (kept in the file as removed).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger("box.owner_sightings")

FILE_NAME = "owner_sightings.json"
KEEP_DAYS = 90.0
WHO_CHARS = 80
WORDS_CHARS = 300


# ---------- the owner's words ----------
_DATE = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?(?!\d)")
_SPANS = (                                   # (words, first day back, last day back) from today
    (re.compile(r"(?<![א-ת])ב?שבוע\s+האחרון(?![א-ת])|(?<![א-ת])השבוע(?![א-ת])"), 6, 0),
    (re.compile(r"(?<![א-ת])ב?ימים\s+האחרונים(?![א-ת])"), 2, 0),
    (re.compile(r"(?<![א-ת])ב?יומיים\s+האחרונים(?![א-ת])|(?<![א-ת])ב?יומיים(?![א-ת])"), 1, 0),
    (re.compile(r"(?<![א-ת])ו?שלשום(?![א-ת])"), 2, 2),
    (re.compile(r"(?<![א-ת])ו?(?:מ|ב)?אתמול(?![א-ת])"), 1, 1),
    (re.compile(r"(?<![א-ת])ו?(?:ה|מה)יום(?![א-ת])"), 0, 0),
)


def told_days(text: str, now: float) -> Optional[Tuple[dt.date, dt.date]]:
    """The past days the owner's words name ("ביומיים האחרונים" -> yesterday..today, "ב 19.10", "אתמול והיום"), as
    (first, last); None when they name no day, or only a day still to come."""
    text = str(text or "")
    today = dt.datetime.fromtimestamp(now).date()
    days: List[dt.date] = []
    for m in _DATE.finditer(text):
        year = int(m.group(3)) if m.group(3) else today.year
        year = year + 2000 if year < 100 else year
        try:
            day = dt.date(year, int(m.group(2)), int(m.group(1)))
        except ValueError:
            continue
        if day <= today:
            days.append(day)
    for pattern, first, last in _SPANS:
        if pattern.search(text):
            days += [today - dt.timedelta(days=first), today - dt.timedelta(days=last)]
    return (min(days), max(days)) if days else None


def day_word(day: dt.date, now: float) -> str:
    """"היום (20.10)" / "אתמול (19.10)" / "שלשום (18.10)" / "15.10"."""
    back = (dt.datetime.fromtimestamp(now).date() - day).days
    word = {0: "היום", 1: "אתמול", 2: "שלשום"}.get(back)
    return f"{word} ({day:%d.%m})" if word else f"{day:%d.%m}"


def days_text(first: dt.date, last: dt.date, now: float) -> str:
    """The days as the owner reads them: "אתמול והיום (19.10–20.10)", "אתמול (19.10)", "ב־14.10–17.10"."""
    if first == last:
        return day_word(first, now)
    today = dt.datetime.fromtimestamp(now).date()
    if last == today and (today - first).days == 1:
        return f"אתמול והיום ({first:%d.%m}–{last:%d.%m})"
    return f"ב־{first:%d.%m}–{last:%d.%m}"


def dates_text(first: Any, last: Any, lang: str = "he") -> str:
    """"ב־19.10" / "ב־19.10–20.10" from the stored days (a receipt has no clock to say "yesterday")."""
    a, b = _day(first), _day(last)
    if a is None or b is None:
        return ""
    on = "ב־" if str(lang).startswith("he") else "on "
    return f"{on}{a:%d.%m}" if a == b else f"{on}{a:%d.%m}–{b:%d.%m}"


_STOP = frozenset("""
היה היו הייתה היתה היום אתמול שלשום השבוע שבוע האחרון האחרונים האחרונה יומיים ימים בימים ביומיים תגיד תבדוק בדוק
האם הוא היא הם הן אתה את אני פה כאן מי מה זה זאת זו אז לא כן שלו שלה שלי אצלי אצלנו בבית עוד כבר אולי באמת בטוח
""".split())
_PREFIX = re.compile(r"^[ושהבלמכ]{1,2}(?=[א-ת]{3,})")


def name_words(text: str) -> set:
    """The words that can name a person, stemmed alike on both sides ("מנסור", "החשמלאי" -> "חשמלא")."""
    out = set()
    for w in re.findall(r"[א-תa-z']+", str(text or "").casefold()):
        if len(w) < 3 or w in _STOP:
            continue
        stem = _PREFIX.sub("", w)[:5]
        if stem not in _STOP:
            out.add(stem)
    return out


def _day(value: Any) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        return None


def covers(record: Dict[str, Any], first: dt.date, last: dt.date) -> bool:
    """Whether the days *first*..*last* fall inside the days the owner said."""
    a, b = _day(record.get("first_day")), _day(record.get("last_day"))
    return bool(a and b) and a <= first and last <= b


# ---------- the store ----------
class OwnerSightings:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _read(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path, encoding="utf-8") as f:
                rows = json.load(f)
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as exc:
            log.warning("owner sightings unreadable (%s); kept as .broken", exc)
            try:
                os.replace(self.path, self.path + ".broken")
            except OSError:
                pass
            return []
        return [r for r in rows if isinstance(r, dict) and r.get("who") and _day(r.get("last_day"))] \
            if isinstance(rows, list) else []

    def _write(self, rows: List[Dict[str, Any]]) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    @staticmethod
    def _alive(record: Dict[str, Any], now: float) -> bool:
        last = _day(record.get("last_day"))
        if record.get("removed_at") or last is None:
            return False
        end = dt.datetime.combine(last, dt.time(23, 59)).timestamp()
        return now - max(end, float(record.get("said_at") or 0)) <= KEEP_DAYS * 86400.0

    def all(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        now = time.time() if now is None else float(now)
        with self._lock:
            rows = self._read()
        return [r for r in rows if self._alive(r, now)]

    def about(self, text: str, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """The live records whose person the words name, newest statement first."""
        said = name_words(text)
        if not said:
            return []
        hits = [r for r in self.all(now) if name_words(str(r.get("who") or "")) & said]
        return sorted(hits, key=lambda r: float(r.get("said_at") or 0), reverse=True)

    def add(self, who: str, words: str, first_day: dt.date, last_day: dt.date,
            events: Sequence[Dict[str, Any]] = (), verb: str = "היה", by: str = "",
            now: Optional[float] = None) -> Dict[str, Any]:
        """Keep one statement. Returns the record with ``already`` (the same person and days were said before:
        nothing new is written). ValueError with no person or the days reversed."""
        who = " ".join(str(who or "").split())[:WHO_CHARS]
        if not who:
            raise ValueError("no person named")
        if first_day > last_day:
            raise ValueError("the days are reversed")
        now = time.time() if now is None else float(now)
        with self._lock:
            rows = self._read()
            same = next((r for r in rows if self._alive(r, now) and r.get("who") == who
                         and r.get("first_day") == first_day.isoformat()
                         and r.get("last_day") == last_day.isoformat()), None)
            if same is not None:
                return dict(same, already=True)
            record = {"id": "T" + uuid.uuid4().hex[:8], "who": who, "words": " ".join(str(words or "").split())[
                :WORDS_CHARS], "verb": verb or "היה", "first_day": first_day.isoformat(),
                      "last_day": last_day.isoformat(),
                      "events": [{"alert_id": str(e.get("alert_id") or ""), "camera": str(e.get("camera") or ""),
                                  "start": float(e.get("start") or 0), "end": float(e.get("end") or 0)}
                                 for e in events if isinstance(e, dict)],
                      "said_at": now, "by": str(by or ""), "removed_at": 0.0}
            rows = [r for r in rows if r.get("removed_at") or self._alive(r, now)] + [record]
            self._write(rows)
        return dict(record, already=False)

    def remove(self, record_id: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Forget one statement (kept as removed). None when it is not live."""
        now = time.time() if now is None else float(now)
        with self._lock:
            rows = self._read()
            for r in rows:
                if r.get("id") == record_id and not r.get("removed_at"):
                    r["removed_at"] = now
                    self._write(rows)
                    return dict(r)
        return None


def store_in(directory: str) -> OwnerSightings:
    return OwnerSightings(os.path.join(directory, FILE_NAME))


def for_services(services: Any) -> Optional[OwnerSightings]:
    """The store beside the assistant's event book (``<events>/owner_sightings.json``), or None without one."""
    book = getattr(services, "events", None)
    directory = getattr(book, "directory", "") if book is not None else ""
    return store_in(directory) if directory else None
