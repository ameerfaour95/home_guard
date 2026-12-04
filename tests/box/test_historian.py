"""Questions about the past read the whole journal (historian.py) and the old events come back (journal_backfill.py)."""
import datetime as dt
import json
import os
import tempfile
import types
import unittest

from home_guard_project.box import journal_backfill
from home_guard_project.box.assistant_v3 import historian as hi


def ts(day: int, hour: int, month: int = 11) -> float:
    return dt.datetime(2026, month, day, hour, 0).timestamp()


class Turn:
    snapshot = types.SimpleNamespace(cameras=[types.SimpleNamespace(name="new_ch3"), types.SimpleNamespace(name="new_ch8")])
    cams = types.SimpleNamespace(keys={"cam3": "new_ch3", "cam8": "new_ch8"})

    def camera_now(self, raw):
        return raw

    def name(self, cam):
        return {"new_ch3": "פרגולה", "new_ch8": "אזור התרנגולות"}.get(cam, cam)


def event(camera, start, text="a man walks"):
    return {"event_id": f"{camera}{start}", "camera": camera, "start": start, "end": start + 60, "people_max": 1,
            "observations": [{"summary": text, "people": 1, "ts": start}]}


class SelectTest(unittest.TestCase):
    def test_places_days_and_hours(self) -> None:
        rows = [event("old_ch8", ts(1, 10)), event("new_ch8", ts(20, 23)), event("new_ch3", ts(20, 10))]
        plan = {"cameras": ["cam8"], "from_day": "", "to_day": "", "from_hour": -1, "to_hour": -1}
        self.assertEqual(len(hi.select(Turn(), rows, plan)), 2)               # the camera's old name too
        self.assertEqual(len(hi.select(Turn(), rows, dict(plan, from_day="2026-11-10"))), 1)
        self.assertEqual(len(hi.select(Turn(), rows, dict(plan, from_hour=22, to_hour=5))), 1)

    def test_a_line_has_the_date_and_the_place_and_no_id(self) -> None:
        line = hi.event_line(Turn(), event("old_ch8", ts(1, 10), "a man feeds chickens"))
        self.assertTrue(line.startswith("1.11 ") and "10:00" in line and "אזור התרנגולות" in line and "ch8" not in line)

    def test_invented_hours_and_dates_are_found(self) -> None:
        self.assertEqual(hi.ungrounded("ב-11.10 ב-12:27", "11.10 ראשון 12:27 | פרגולה"), [])
        self.assertEqual(hi.ungrounded("ב-12.10 ב-12:28", "11.10 ראשון 12:27 | פרגולה"), ["12:28", "12.10"])


class CarTest(unittest.TestCase):
    def test_the_last_sighting_says_no_direction(self) -> None:
        car = lambda day: {"camera": "site_ch6", "start": dt.datetime(2026, 12, day, 8, 51).timestamp(),
                           "entities": [{"kind": "vehicle", "owner_label": "הרכב שלך"}]}
        got = hi.car_sightings(Turn(), [car(1), car(3), car(2)])
        self.assertEqual(len(got), 1)
        self.assertIn("3.12 at 08:51", got[0])
        self.assertIn("came or left is not known", got[0])


class OurPlaceTest(unittest.TestCase):
    def test_only_the_neighbours_places_are_kept_quiet(self) -> None:
        from home_guard_project.box.assistant_v3.handlers import our_place
        for text in ("פה התרנגולות שלנו", "זה מיקום של התרנגולות שלנו", "המחסן שלי", "התרנגולות נמצאות במצלמה 8"):
            self.assertTrue(our_place(text), text)
        for text in ("זה הבית של השכן", "זו החניה של הבניין", "זה לא שלנו", "זו החניה של יוסי", "החצר של השכנים שלנו"):
            self.assertFalse(our_place(text), text)


class BackfillTest(unittest.TestCase):
    def test_dropped_events_come_back_once_under_the_new_site(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            old = {"id": "a", "camera": "old_ch3", "opened": ts(9, 9, 10), "closed": ts(9, 9, 10) + 60, "people_max": 2,
                   "observations": [{"ts": ts(9, 9, 10), "label": "normal", "summary": "men build a pergola", "people": 2}]}
            with open(os.path.join(d, "events.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(old) + "\n")
            self.assertEqual(journal_backfill.backfill(d, {"old": "new"}), 1)
            self.assertEqual(journal_backfill.backfill(d, {"old": "new"}), 0)
            with open(os.path.join(d, "events_archive.jsonl"), encoding="utf-8") as f:
                self.assertEqual(json.loads(f.readline())["camera"], "new_ch3")


if __name__ == "__main__":
    unittest.main()
