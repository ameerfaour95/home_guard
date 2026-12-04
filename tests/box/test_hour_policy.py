"""Outside 00:00-05:00 a "suspicious" is only an act wrong whoever does it (owner, 2026-10-22 and 2026-12-04)."""
import datetime as dt
import types
import unittest
from unittest import mock

import numpy as np

from home_guard_project.box import day_activity, hour_policy as hp, inference as inf
from test_guard_events import CAM, HE, Backend, GuardCase, answer


def at(hour: int) -> float:
    return dt.datetime(2026, 12, 2, hour, 30).timestamp()


class PolicyTest(unittest.TestCase):
    def test_his_family_by_day_and_in_the_evening(self) -> None:
        for text in ("A person walks up to a parked car, looks inside through the window while holding a lit phone.",
                     "A person wearing a hooded jacket walks up the stairs.", "A man carries a box across the driveway.",
                     "A man walks across the patio, then approaches a door and appears to try opening it."):
            self.assertTrue(hp.lowers("suspicious", text, at(14)), text)
            self.assertTrue(hp.lowers("suspicious", text, at(21)), text)
            self.assertFalse(hp.lowers("suspicious", text, at(2)), text)

    def test_clearly_wrong_stays_at_any_hour(self) -> None:
        for text in ("A man climbs over the fence.", "A person forces the door with a crowbar.", "He is holding a knife.",
                     "A person in a hood tries to open the car door.", "A man with his face covered is tampering with a lock.",
                     "Someone hides behind the car."):
            self.assertFalse(hp.lowers("suspicious", text, at(14)), text)

    def test_a_red_is_never_touched(self) -> None:
        self.assertFalse(hp.lowers("escalation", "a man walks", at(14)))

    def test_the_night_may_be_set(self) -> None:
        self.assertEqual(hp.hours_of({"night_start_hour": 23, "night_end_hour": 6}), (23, 6))
        self.assertTrue(hp.is_night(at(23), (23, 6)) and hp.is_night(at(5), (23, 6)) and not hp.is_night(at(7), (23, 6)))


class WorkerTest(GuardCase):
    def work(self, hour: int, why: str, activity: bool = True, policy: str = "on"):
        ts = at(hour)
        job = inf.AlertJob(camera=CAM, stem=f"{CAM}_{int(ts)}_alert", ts=ts, labels=["person"], input_meta={})
        told = mock.Mock(return_value={"action": "ask"})
        store = types.SimpleNamespace() if activity else None
        with mock.patch.object(inf, "DAY_ACTIVITY", store), mock.patch.object(inf, "_day_activity_look", told):
            inf._worker(Backend(answer("suspicious", people=1, why=why, summary=why)),
                        dict(HE, hour_policy=policy), {}, inf.AlertSettings(), CAM,
                        [np.zeros((4, 4, 3), np.uint8)] * 4, self.assistant, job)
        return job, told

    def test_an_ordinary_act_in_the_evening_is_told_as_an_activity(self) -> None:
        job, told = self.work(21, "a person opens the door of a parked car")
        self.assertEqual(self.assistant.sent, [])
        self.assertEqual(job.alert["downgraded"], "ordinary at this hour")
        self.assertIs(told.call_args.kwargs.get("told"), True)         # it always reaches him

    def test_at_night_it_is_an_alert(self) -> None:
        self.work(2, "a person opens the door of a parked car")
        self.assertEqual(len(self.assistant.sent), 1)

    def test_shadow_changes_nothing(self) -> None:
        job, _ = self.work(21, "a person opens the door of a parked car", policy="shadow")
        self.assertEqual(len(self.assistant.sent), 1)
        self.assertEqual(job.alert["label"], "suspicious")
        self.assertEqual(job.alert["hour_policy_shadow"], "would be normal")
        self.assertTrue(hp.is_on({"hour_policy": True}) and not hp.is_on({}) and not hp.is_on(None))

    def test_without_the_neutral_message_nothing_is_lowered(self) -> None:
        self.work(21, "a person opens the door of a parked car", activity=False)
        self.assertEqual(len(self.assistant.sent), 1)


class FreshTest(unittest.TestCase):
    def test_the_evening_is_never_swallowed_by_the_morning(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            clock = [at(9)]
            judge = lambda *a: {"same": store.threads[-1].id if store.threads else "", "name": "אישה בכניסה"}
            store = day_activity.DayActivity(f"{d}/a.json", judge=judge, names=lambda c: "כניסה", lang="he",
                                             is_dark=lambda ts: ts > at(17), now=lambda: clock[0])
            first = store.look(CAM, at(9), 1, "a woman walks")
            store.sent(first.thread["id"], first.action, 1, at(9), 1, 5)
            clock[0] = at(22)
            self.assertFalse(store.look(CAM, at(21), 1, "a person opens a car door").sends)
            again = store.look(CAM, at(22), 1, "a person opens a car door", fresh=True)
            self.assertTrue(again.sends and again.new)
            store.sent(again.thread["id"], again.action, 1, at(22), 1, 6)
            self.assertFalse(store.look(CAM, at(22) + 600, 1, "a person opens a car door", fresh=True).sends)


if __name__ == "__main__":
    unittest.main()
