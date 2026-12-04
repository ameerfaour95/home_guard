"""Follow-ups to an answer about the past (owner's chat of 2026-12-04 11:20-11:28): "of it", "all of them", "I meant in
the past" and a complaint are about the events just found; every answer comes with its clip; never live video."""
import datetime as dt
import json
import os
import tempfile
import types
import unittest
from unittest import mock

from home_guard_project.box import watches
from home_guard_project.box.assistant_v3 import historian as hi
from home_guard_project.box.assistant_v3.acts import Act, Understanding
from home_guard_project.box.brain.memory import ChatState

NOW = dt.datetime(2026, 12, 4, 11, 21).timestamp()
CAM = "v2_ch6"


def at(day: int, hour: int, minute: int, month: int = 11) -> float:
    return dt.datetime(2026, month, day, hour, minute).timestamp()


def event(eid, start, *said, people=1):
    return {"event_id": eid, "camera": CAM, "start": start, "end": start + 60, "people_max": people,
            "alert_ids": [f"{CAM}_{int(start) + i * 20}_alert" for i in range(len(said))],
            "observations": [{"summary": s, "people": people, "ts": start + i * 20} for i, s in enumerate(said)]}


RED = [event("r1", at(26, 15, 57), "A person wearing a red headscarf walks"),
       event("r2", at(26, 16, 33), "Two men stand by a car", "A woman wearing a red headscarf carries a child"),
       event("r3", at(2, 16, 20, 12), "A person wearing a red head covering walks")]
WATER = event("w1", at(4, 6, 42, 12), "A man walks out of the house carrying a large blue water jug")


class Model:
    """Answers by the JSON schema it is asked for; keeps what it was given."""

    def __init__(self, plan, answer):
        self.plan, self.answer, self.seen = plan, answer, []

    def chat(self, messages, tools=None, json_schema=None, **_):
        self.seen.append(messages[-1]["content"])
        got = self.plan if json_schema is hi.PLAN_SCHEMA else self.answer
        return types.SimpleNamespace(content=json.dumps(got) if got is not None else "", usage=(1, 1), error="")


class Deliver:
    def __init__(self):
        self.sent = []

    def video(self, chat, path, caption="", **_):
        self.sent.append(os.path.basename(path))
        return {"ok": True, "message_id": 1}

    def photo(self, chat, path, caption="", **_):
        self.sent.append("photo")
        return {"ok": True, "message_id": 1}


def plan(**kw):
    return dict({"past": True, "want": "answer", "which": [], "all": False, "cameras": [], "from_day": "", "to_day": "",
                 "from_hour": -1, "to_hour": -1, "looking_for": "a woman with a red headscarf", "words": []}, **kw)


class FollowUpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = self.dir.name
        self.rows = RED + [WATER]
        for r in self.rows:
            for a in r["alert_ids"]:
                for rel in (f"meta/{CAM}/d/{a}.meta.json", f"clips/{a}.mp4"):
                    os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
                    with open(os.path.join(root, rel), "w", encoding="utf-8") as f:
                        f.write(json.dumps({"clip_path": f"clips/{a}.mp4"}))
        self.deliver, self.state = Deliver(), ChatState()
        self.watches = watches.Watches(os.path.join(root, "watches.json"), lambda c: {}, lambda p: [],
                                       lambda *a: True, now=lambda: NOW)
        for target, value in (("journal", lambda t: self.rows), ("told_lines", lambda t: []), ("named_cars", lambda t: []),
                              ("_note", lambda *a: None), ("places", lambda t: "")):
            p = mock.patch.object(hi, target, value)
            p.start()
            self.addCleanup(p.stop)

    def turn(self, text, *acts, alert=None):
        services = types.SimpleNamespace(roots=lambda: [self.dir.name], deliver=self.deliver, work_dir=self.dir.name,
                                         watches=self.watches)
        cam = types.SimpleNamespace(name=CAM, aliases=())
        snap = types.SimpleNamespace(cameras=[cam], camera=lambda c: cam)
        return types.SimpleNamespace(
            text=text, now=NOW, alert=alert, state=self.state, snapshot=snap, und=Understanding(acts=list(acts)), called=[],
            cams=types.SimpleNamespace(keys={"cam6": CAM}), camera_now=lambda c: c, name=lambda c: "כניסה ראשית",
            mem=types.SimpleNamespace(records=lambda: []),
            plan=types.SimpleNamespace(final=None, evidence=[], notes=[], done=[], trace=[]),
            ctx=types.SimpleNamespace(services=services, chat_id="1", threaded=False, lang="he"))

    def run_turn(self, text, p, a, *acts):
        t = self.turn(text, *acts)
        model = Model(p, a)
        self.trace = []
        return t, hi.answer(t, model, model, {}, self.trace), model

    def ask_red(self):
        return self.run_turn("מתי אישה עם כובע אדום היתה בכניסה", plan(), {"answer": "ב-26.11 ב-15:57 וב-16:33.", "lines": [0, 1]},
                             Act(act="question_history"))

    def test_an_answer_comes_with_its_clips_and_the_matching_one_of_the_event(self) -> None:
        t, ok, _ = self.ask_red()
        self.assertTrue(ok)
        self.assertEqual(self.deliver.sent, [f"{RED[0]['alert_ids'][0]}.mp4", f"{RED[1]['alert_ids'][1]}.mp4"])

    def test_all_of_them_is_the_events_just_found(self) -> None:
        self.ask_red()
        self.deliver.sent.clear()
        act = Act(act="command", command="send_video")
        self.assertEqual(hi.asks(self.turn("תן לי את כולם", act)), "media")
        t, ok, model = self.run_turn("תן לי את כולם שוב", plan(want="video", which=[1, 2], all=True),
                                     {"answer": "אלה כל הפעמים.", "lines": [0, 1]}, act)
        self.assertTrue(ok)
        self.assertEqual(len(self.deliver.sent), 2)
        self.assertEqual(self.state.prefs[hi.FOUND]["events"], "r2,r1")          # he can ask for them again
        self.assertFalse(any("water" in x for x in model.seen[1:]))               # only the events found, not the journal
        self.assertEqual(t.und.acts, [])                                        # nothing live after it

    def test_a_complaint_after_a_past_answer_searches_again(self) -> None:
        self.assertEqual(hi.asks(self.turn("למה אתה לא עונה למה שאני מבקש", Act(act="complaint"))), "")
        self.ask_red()
        self.assertEqual(hi.asks(self.turn("למה אתה לא עונה למה שאני מבקש", Act(act="complaint"))), "follow")
        t, ok, model = self.run_turn("זה לא הסרטון", plan(want="video"), {"answer": "ב-2.12 ב-16:20.", "lines": [2]},
                                     Act(act="complaint"), Act(act="command", command="send_video"))
        self.assertTrue(ok)
        self.assertEqual(self.deliver.sent[-1], f"{RED[2]['alert_ids'][0]}.mp4")
        self.assertIn("already sent", model.seen[0])

    def test_a_past_when_is_no_watch(self) -> None:
        past = "תן לי מתי בנאדם יצא מהכניסה כדי להחליף את מיכל מים"
        self.assertEqual(hi.asks(self.turn(past, Act(act="watch_request"))), "follow")
        for later in ("תודיע לי כשהוא יוצא", "ברגע שהיא יוצאת תן לי דיווח", "אם מגיע שליח תעדכן אותי"):
            self.assertEqual(hi.asks(self.turn(later, Act(act="watch_request"))), "", later)
        t, ok, _ = self.run_turn(past, plan(), {"answer": "היום ב-06:42.", "lines": [3]}, Act(act="watch_request"))
        self.assertTrue(ok)
        self.assertEqual(t.und.acts, [])
        self.assertEqual(self.deliver.sent, [f"{WATER['alert_ids'][0]}.mp4"])

    def test_i_meant_in_the_past_cancels_the_wrong_watch(self) -> None:
        self.watches.add("1", CAM, "", watches.EVENT, "מיכל מים", [], about="מיכל מים")
        self.state.add_turn("1", "תן לי מתי בנאדם יצא", "סגור, אשלח לך תמונה", [], [], NOW - 14)
        self.state.turns[-1]["v3"] = {"acts": [{"act": "watch_request"}]}
        self.assertEqual(hi.asks(self.turn("הכוונה בעבר", Act(act="complaint"))), "follow")
        t, ok, _ = self.run_turn("הכוונה בעבר", plan(), {"answer": "היום ב-06:42.", "lines": [3]}, Act(act="complaint"))
        self.assertTrue(ok)
        self.assertEqual(self.watches.active("1"), [])

    def test_a_past_request_that_fails_gets_no_live_video(self) -> None:
        self.ask_red()
        t, ok, _ = self.run_turn("תביא סרטון של זה", plan(want="video", which=[1, 2]), None,
                                 Act(act="command", command="send_video"))
        self.assertTrue(ok)
        self.assertEqual(t.und.acts, [])
        self.assertIn("לא הצלחתי", t.plan.final)

    def test_the_words_find_every_event_the_reading_model_missed(self) -> None:
        self.assertEqual(hi.by_words(self.rows, [["red"], ["scarf", "headscarf", "head cover", "hat"]]), [0, 1, 2])
        self.assertEqual(hi.by_words(self.rows, [["red"], ["hat"]]), [0, 1, 2])      # a hat is a headscarf to the machine
        self.assertEqual(hi.by_words(self.rows, [["jug", "bottle"], ["water"]]), [3])
        self.assertEqual(hi.by_words(self.rows, []), [])

    def test_the_clips_are_the_ones_the_answer_names(self) -> None:
        _, ok, _ = self.run_turn("מתי", plan(), {"answer": "ב-26.11 ב-16:33.", "lines": [0, 2, 1]}, Act(act="question_history"))
        self.assertTrue(ok)
        self.assertEqual(self.deliver.sent, [f"{RED[1]['alert_ids'][1]}.mp4"])

    def test_today_is_said_as_today(self) -> None:
        self.assertEqual(hi.say_today("ב-4.12 ב-06:42 וב-3.12 ב-07:00, ב-14.12 וב-4.11", NOW),
                         "היום ב-06:42 ואתמול ב-07:00, ב-14.12 וב-4.11")
        self.assertEqual(hi.say_today("ב־4.12 ב־06:42", NOW), "היום ב־06:42")
        self.assertEqual(hi.say_today("בסרטון מ-3.12 ב-22:21", NOW), "בסרטון מאתמול ב-22:21")
        self.assertEqual(hi.say_today("לא מצאתי אתמול, ב-3.12, כלום", NOW), "לא מצאתי אתמול, כלום")

    def test_show_me_is_two_clips_and_all_is_all(self) -> None:
        self.run_turn("היה מישהו?", plan(), {"answer": "כן.", "lines": []}, Act(act="question_history"))
        self.deliver.sent.clear()
        self.state.prefs[hi.FOUND] = {"ts": NOW, "asked": "anyone", "events": "r1,r2,r3,w1", "sent": ""}
        self.run_turn("תראה לי", plan(want="video", which=[1, 2, 3, 4], all=True), {"answer": "אלה.", "lines": [0]},
                      Act(act="command", command="send_video"))
        self.assertEqual(len(self.deliver.sent), hi.MAX_MEDIA)

    def test_the_last_one_is_that_one_also_when_already_sent(self) -> None:
        self.ask_red()                                          # both clips went out
        self.deliver.sent.clear()
        self.run_turn("תראה לי את האחרונה", plan(want="video", which=[1]), {"answer": "ב-16:33.", "lines": [0]},
                      Act(act="command", command="send_video"))
        self.assertEqual(self.deliver.sent, [f"{RED[1]['alert_ids'][1]}.mp4"])

    def test_the_last_clip_shown_is_the_one_he_speaks_of(self) -> None:
        self.ask_red()                                          # both went out
        self.run_turn("תראה לי את הראשונה", plan(want="video", which=[2]), {"answer": "ב-15:57.", "lines": [0]},
                      Act(act="command", command="send_video"))
        self.assertEqual(hi.last_clip(self.turn("זה הבן שלי"))["event_id"], RED[0]["event_id"])

    def test_all_of_them_again_is_not_sent_twice(self) -> None:
        self.ask_red()
        self.deliver.sent.clear()
        t, ok, _ = self.run_turn("תן לי את כולם", plan(want="video", which=[1, 2], all=True), None,
                                 Act(act="command", command="send_video"))
        self.assertTrue(ok)
        self.assertEqual(self.deliver.sent, [])
        self.assertIn("כבר שלחתי", t.plan.final)

    def test_a_rejected_clip_is_not_sent_again(self) -> None:
        self.ask_red()
        self.deliver.sent.clear()
        _, _, model = self.run_turn("זה לא מה שביקשתי", plan(want="video", words=[["red"]]),
                                    {"answer": "צודק, לא מצאתי סרטון אחר.", "lines": []}, Act(act="complaint"))
        self.assertEqual(self.deliver.sent, [])
        self.assertIn("The clips he got were wrong", model.seen[-1])

    def test_none_with_a_clip_is_asked_again(self) -> None:
        t, ok, model = self.run_turn("מתי אישה עם כובע אדום הייתה?", plan(words=[["red"]]),
                                     {"answer": "לא ראיתי אישה עם כובע אדום.", "lines": [0]}, Act(act="question_history"))
        self.assertTrue(ok)
        self.assertEqual(self.deliver.sent, [])                 # it still says none: no clip with it
        self.assertIn("and yet answered", model.seen[-1])

    def test_an_hour_still_to_come_is_yesterday(self) -> None:
        at = hi.dt.datetime(2026, 12, 4, 9, 10).timestamp()
        self.assertEqual(hi.say_today("כן, היום ב־22:21 נראו אנשים", at), "כן, אתמול ב־22:21 נראו אנשים")
        self.assertEqual(hi.say_today("היום ב-06:42", at), "היום ב-06:42")

    def test_a_day_before_the_journal_is_a_wrong_year(self) -> None:
        self.run_turn("מתי הרכב הגיע?", plan(from_day="2020-10-15", to_day="2020-10-15"), {"answer": "ב-16:33.", "lines": [0]},
                      Act(act="question_history"))
        self.assertTrue(self.deliver.sent)

    def test_none_is_not_believed_when_the_events_show_people(self) -> None:
        t, ok, model = self.run_turn("היה מישהו בלילה?", plan(looking_for="anyone"), {"answer": "לא היה אף אחד.", "lines": []},
                                     Act(act="question_history"))
        self.assertFalse(ok)                                    # the writer answers, from the day's events
        self.assertIsNone(t.plan.final)
        self.assertIn("Read them again", model.seen[-1])

    def test_you_repeat_yourself_gets_no_repeat(self) -> None:
        self.ask_red()
        self.assertEqual(hi.asks(self.turn("אתה חוזר על עצמך", Act(act="complaint", issue="repetition"))), "")

    def test_an_alert_since_moves_the_talk(self) -> None:
        self.ask_red()
        self.assertTrue(hi.last_clip(self.turn("זה הבן שלי")))
        self.state.turns.append({"kind": "alert", "ts": NOW + 1, "handles": []})
        self.assertEqual(hi.asks(self.turn("זה בסדר", Act(act="alert_feedback"))), "")
        self.assertEqual(hi.last_clip(self.turn("זה הבן שלי")), {})

    def test_that_is_no_courier_is_about_the_answer(self) -> None:
        self.ask_red()
        t, ok, _ = self.run_turn("לא, זה לא אישה", plan(words=[["dog"]]), {"answer": "לא מצאתי אחרת.", "lines": []}, Act(act="alert_feedback"))
        self.assertTrue(ok)
        self.assertEqual(t.und.acts, [])

    def test_the_now_of_a_complaint_is_not_live(self) -> None:
        self.ask_red()
        self.assertEqual(hi.asks(self.turn("מקודם הצלחת עכשיו לא", Act(act="complaint"), Act(act="command", command="send_video"))),
                         "media")

    def test_a_live_request_stays_live(self) -> None:
        self.ask_red()
        self.assertEqual(hi.asks(self.turn("תביא לי סרטון של עכשיו", Act(act="command", command="send_video"))), "")
        t, ok, _ = self.run_turn("תביא סרטון מהפרגולה", plan(past=False), None, Act(act="command", command="send_video"))
        self.assertFalse(ok)
        self.assertEqual(len(t.und.acts), 1)

    def test_a_reply_to_an_alert_is_about_that_alert(self) -> None:
        self.ask_red()
        self.assertEqual(hi.asks(self.turn("זה לא נכון", Act(act="complaint"), alert={"alert_id": "x"})), "")

    def test_what_was_found_survives_the_chat_file(self) -> None:
        self.ask_red()
        again = ChatState.from_dict(json.loads(json.dumps(self.state.to_dict())))
        self.assertEqual(again.prefs[hi.FOUND], self.state.prefs[hi.FOUND])


if __name__ == "__main__":
    unittest.main()
