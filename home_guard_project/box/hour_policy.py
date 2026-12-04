"""What the hour says about a "suspicious": the owner's rules of 2026-10-22, applied in code after the Eye answered.

He said (interview, 2026-10-22; again 2026-12-04: "always say חשוד which is not clear why"):

- Night is 00:00-05:00. There a suspicious stays a suspicious.
- The rest of the day and the evening, suspicious things are very rare: 🟡 only for an act that is clearly wrong
  whoever does it (:func:`clearly_wrong`): forcing or breaking something, climbing over or in, a weapon, hurting
  someone, hiding, carrying things off by stealth. A hand on a car's door, a phone's light, a hood, a box carried across the yard
  or "looking around" is his own family nearly every time: it is told as an ordinary activity, never as חשוד.
- An escalation is never touched here: a crime in progress is red at any hour.

2026-11-04 to 12-03 the box sent 75 suspicious alerts; nearly all were the family at their own door and car, workers,
or the neighbour. The level is lowered, the event is kept and told by the day activity messages, so nothing is lost.

Pure functions over words and a clock; the Eye's prompt is not changed (it must not know the hour: owner rule).
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Mapping, Optional, Tuple

NIGHT = (0, 5)                 # box.yaml night_start_hour / night_end_hour

# Acts that are wrong at any hour, whoever does them. Short on purpose (the owner: a long list biases to "suspicious").
_CLEARLY_WRONG = re.compile("|".join(f"(?:{p})" for p in [
    # forcing, breaking, damage
    r"\b(?:forc(?:e|es|ed|ing)|pry(?:ing)?|pries|pried|smash\w*|shatter\w*|kick(?:s|ed|ing)?|ram(?:s|med|ming)|vandali\w+|damag(?:e|es|ed|ing)|destroy\w*|crowbar|lock ?pick\w*)\b",
    r"\bbr(?:eak|eaks|eaking|oke)\b(?! (?:a )?(?:up )?(?:concrete|stone|stones|rock|rocks|ground|tiles?|pavement)\b)",
    r"\b(?:spray|paint)(?:s|ed|ing)? (?:the |a )?(?:wall|door|camera|car)",
    r"\b(?:cover|block|hit|grab|turn)(?:s|ed|ing)? (?:the |a )?camera",
    # getting in or over
    r"\bclimb(?:s|ed|ing)? (?:up |down |onto |on |off )?(?:over|through|into|in|out|the (?:\w+ )?(?:fence|wall|gate|balcony|window)|a (?:\w+ )?(?:fence|wall|gate|window))",
    r"\b(?:jump|vault|scal|crawl)(?:e?s|ed|ing)? (?:\w+ )?(?:over|through|off|into|under|the (?:fence|wall|gate)|a (?:fence|wall|gate))",
    r"\btrespass\w*\b", r"\bbreak-?in\b", r"\bburglar\w*\b", r"\bintrud\w+\b",
    # taking what is not theirs
    r"\b(?:steal(?:s|ing)?|stole|theft|thief|rob(?:s|bed|bing|bery)?|snatch\w*|shoplift\w*|rummag\w*|ransack\w*)\b",
    r"\bflee(?:s|ing)?\b|\bfled\b",
    # weapons and hurting
    r"\b(?:weapon|gun|handgun|pistol|rifle|knife|machete|firearm)s?\b",
    r"\b(?:attack|assault|fight|punch|beat|strik|struck|stab|shoot|strangl|chok|threaten|restrain)(?:s|es|ed|ing)?\b",
    r"\b(?:push|shov|drag|slap|hit)(?:e?s|ed|ing|ged|ging|ped|ping|ting)? (?:the |a |an |another |him\b|her\b|someone)(?:\w+ )?(?:person|man|woman|child|individual|people|boy|girl)?",
    r"\bphysical (?:altercation|confrontation|struggle)\b|\baltercation\b|\bstruggl\w+\b",
    r"\b(?:lies|lying|lays|laying|collapsed|unconscious|motionless)\b(?: \w+){0,3} (?:floor|ground|street|road|still)",
    r"\b(?:fire|flames?|smoke|arson|explo\w+|petrol|gasoline|lighter fluid)\b",
    # stealth
    r"\bhid(?:es?|ing) (?:behind|under|in|from)\b", r"\bsneak\w*\b", r"\bcrouch\w* (?:behind|under|beneath|near (?:the |a )?(?:door|window|car))",
    r"\bpeer(?:s|ed|ing)? (?:in|into|through) (?:the |a )?(?:\w+ )?(?:window|house|door)", r"\bbalaclava\b|\bski mask\b",
    # the owner's language
    r"פורץ", r"פריצה", r"שובר", r"מנפץ", r"מטפס", r"גונב", r"גניבה", r"נשק", r"סכין", r"אקדח", r"תוקף", r"מכה את", r"מתחבא", r"מסתתר", r"שריפה", r"להבות",
]), re.IGNORECASE)


# A hidden face alone is clothes (a hood in winter, a headscarf), and a hand on a car's door alone is the family. The two
# together are what real break-ins look like (eval_set_v2): that stays a suspicious at any hour.
_HIDDEN = re.compile(r"\bhood(?:ed|s)?\b|\bhoodies?\b|\b(?:face[- ]?)?masks?(?:ed)?\b|\bmasked\b"
                     r"|\b(?:hidden|covered|concealed|obscured) (?:faces?|identit\w+)\b"
                     r"|\b(?:hid(?:es|ing)?|cover(?:s|ing)?|conceal(?:s|ing)?|obscur(?:es|ing)?) (?:his |her |their |the )?(?:faces?|identit\w+)\b"
                     r"|\bfaces? (?:is |are |was |were )?(?:hidden|covered|concealed|obscured)", re.IGNORECASE)
_HANDS_ON = re.compile(r"\b(?:try|tries|tried|trying|attempt(?:s|ed|ing)?) to (?:open|enter|get|gain|access|unlock|remove|take)"
                       r"|\btamper\w*|\bcrouch\w*|\b(?:door|car) handles?\b|\btest(?:s|ing)? (?:the |a )?(?:\w+ )?(?:door|handle|lock)"
                       r"|\b(?:interact|fiddl|manipulat)\w* with (?:the |a )?(?:\w+ ){0,2}(?:doors?|locks?|handles?|windows?|cars?|vehicles?|bicycles?|bikes?|gates?)"
                       r"|\b(?:take|takes|taking|took|pick(?:s|ed|ing)? up|grab(?:s|bed|bing)?|remov\w+) (?:an? |the |some )?(?:\w+ ){0,2}(?:objects?|items?|packages?|parcels?|boxe?s?|bicycles?|bikes?|bags?|something)"
                       r"|\blook(?:s|ed|ing)? (?:in|into|inside|through)\b|\bpeer\w*", re.IGNORECASE)


def hours_of(settings: Optional[Mapping[str, Any]]) -> Tuple[int, int]:
    def read(key: str, default: int) -> int:
        try:
            return int((settings or {}).get(key, default)) % 24
        except (TypeError, ValueError):
            return default

    return read("night_start_hour", NIGHT[0]), read("night_end_hour", NIGHT[1])


def is_on(settings: Optional[Mapping[str, Any]]) -> bool:
    """box.yaml ``hour_policy: on``. Anything else is shadow: logged, no alert changes. On eval_set_v2 the rule lowers
    98 of 124 real incidents outside the night, so it is live only when the owner says so (2026-12-04)."""
    value = (settings or {}).get("hour_policy")
    return value is True or str(value).strip().lower() == "on"


def is_night(ts: float, hours: Tuple[int, int] = NIGHT) -> bool:
    start, end = hours
    hour = dt.datetime.fromtimestamp(float(ts)).hour
    return start <= hour < end if start <= end else (hour >= start or hour < end)


def clearly_wrong(text: str) -> str:
    """The words in *text* (the Eye's summary and reason) that are wrong at any hour, "" when there are none."""
    text = str(text or "")
    m = _CLEARLY_WRONG.search(text)
    if m:
        return m.group(0)
    hidden, act = _HIDDEN.search(text), _HANDS_ON.search(text)
    return f"{hidden.group(0)} + {act.group(0)}" if hidden and act else ""


def lowers(label: str, text: str, ts: float, hours: Tuple[int, int] = NIGHT) -> bool:
    """A "suspicious" outside the night whose words name nothing clearly wrong: told as an ordinary activity."""
    return label == "suspicious" and not is_night(ts, hours) and not clearly_wrong(text)
