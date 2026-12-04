# -*- coding: utf-8 -*-
"""What the owner TOLD the box about who was here (owner_sightings.py), replayed on his chat of 2026-10-20.

10:54 "מנסור החשמלאי היה פה ביומיים האחרונים" was read as a mark of people from now on; with no hour it asked "עד
איזו שעה הם עובדים?" and saved nothing (the 2026-10-20 fix then made it a history question: still nothing saved, and
the answer contradicted him). At 21:21-21:23 "was Mansour here today / yesterday / on 19.10, so who was it?" was
answered three times with "no visual identification", from the plate reader. 2026-10-22 the owner: "I asked about
something from this week and it didn't remember, even though it alerted on it and we talked about it."

Now his statement is kept (who, the days he said, the alert it was about) with a true receipt and Undo, for 90 days
and across restarts, and every later question about that person reads it first.
"""
import datetime as dt
import json
import os
import tempfile
import unittest

from home_guard_project.box import eval_chat as ec
from home_guard_project.box import owner_sightings as os_
from home_guard_project.box.assistant_v3 import AssistantV3
from home_guard_project.box.brain.memory import ChatMemory
from home_guard_project.box.brain.receipts import ReceiptBook

from test_assistant_v3 import FakeModel, act, acts_for

DAY = "2026-10-20"
HOUSE = {"cameras": ["ameer_v2_ch3", "ameer_v2_ch5", "ameer_v2_ch6"],
         "aliases": {"ameer_v2_ch3": ["פרגולה"], "ameer_v2_ch6": ["כניסה ראשית"]}}
MANSOUR = {"plate": "1609875", "label": "הרכב של החשמלאי מנסור", "description": "לבן", "camera": "ameer_v2_ch3"}
DOOR = {"id": "ameer_v2_ch6_1792478230_alert", "camera": "ameer_v2_ch6", "time": "09:37:10", "label": "suspicious",
        "summary": "Two men stand at the front door; one tries the handle and works the lock with a tool."}
SAID = "מנסור החשמלאי היה פה ביומיים האחרונים"
TODAY_Q = "תגיד מנסור היה פה היום?"
YESTERDAY_Q = "תבדוק אתמול אם הוא היה פה"
DATE_Q = "האם ב 19.10 הוא לא היה פה ? אז מי זה?"


def at(clock: str, day: str = DAY) -> float:
    return dt.datetime.strptime(f"{day} {clock}", "%Y-%m-%d %H:%M:%S").timestamp()


class ToldDaysTests(unittest.TestCase):
    NOW = at("10:54:22")

    def days(self, text: str, now: float = NOW):
        got = os_.told_days(text, now)
        return None if got is None else tuple(d.isoformat() for d in got)

    def test_the_owner_words_for_past_days(self):
        self.assertEqual(self.days(SAID), ("2026-10-19", "2026-10-20"))
        self.assertEqual(self.days("הוא היה פה אתמול"), ("2026-10-19", "2026-10-19"))
        self.assertEqual(self.days("מנסור היה פה היום"), ("2026-10-20", "2026-10-20"))
        self.assertEqual(self.days("האם ב 19.10 הוא לא היה פה"), ("2026-10-19", "2026-10-19"))
        self.assertEqual(self.days("היה פה שלשום"), ("2026-10-18", "2026-10-18"))
        self.assertEqual(self.days("היה פה בשבוע האחרון"), ("2026-10-14", "2026-10-20"))
        self.assertEqual(self.days("היו פה אתמול והיום"), ("2026-10-19", "2026-10-20"))
        self.assertIsNone(self.days("מנסור החשמלאי"))
        self.assertIsNone(self.days("יבוא ב 25.10"))                 # a future day is no past presence

    def test_days_as_he_reads_them(self):
        d = dt.date.fromisoformat
        self.assertEqual(os_.days_text(d("2026-10-19"), d("2026-10-20"), self.NOW), "אתמול והיום (19.10–20.10)")
        self.assertEqual(os_.days_text(d("2026-10-19"), d("2026-10-19"), self.NOW), "אתמול (19.10)")
        self.assertEqual(os_.days_text(d("2026-10-20"), d("2026-10-20"), self.NOW), "היום (20.10)")
        self.assertEqual(os_.days_text(d("2026-10-14"), d("2026-10-17"), self.NOW), "ב־14.10–17.10")


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="told_")
        self.now = at("10:54:22")

    def add(self, store, who="מנסור החשמלאי", first="2026-10-19", last="2026-10-20", now=None):
        return store.add(who, SAID, dt.date.fromisoformat(first), dt.date.fromisoformat(last),
                         events=[{"alert_id": DOOR["id"], "camera": "ameer_v2_ch6", "start": at("09:37:10"),
                                  "end": at("09:54:00")}], by="Hello_24", now=now or self.now)

    def test_kept_across_a_restart_and_found_by_name(self):
        rec = self.add(os_.store_in(self.dir))
        self.assertFalse(rec["already"])
        again = os_.store_in(self.dir)                       # a new process reads the same file
        for question in (TODAY_Q, "האם מנסור החשמלאי היה פה בשבוע האחרון?", "החשמלאי היה פה?"):
            found = again.about(question, at("21:21:43"))
            self.assertEqual([r["id"] for r in found], [rec["id"]], question)
        self.assertEqual(again.about("הגנן היה פה היום?", at("21:21:43")), [])
        self.assertEqual(again.about(YESTERDAY_Q, at("21:22:12")), [])          # no name: nothing guessed

    def test_the_same_words_twice_are_one_record(self):
        store = os_.store_in(self.dir)
        first = self.add(store)
        second = self.add(store, now=self.now + 60)
        self.assertTrue(second["already"])
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(len(store.all(self.now + 60)), 1)

    def test_kept_ninety_days_then_gone(self):
        # owner, 2026-10-22: the journal's text with his words attached is kept 90 days (clips 30, facts until changed)
        store = os_.store_in(self.dir)
        rec = self.add(store)
        self.assertEqual(len(store.about("מנסור", self.now + 14 * 86400)), 1)
        self.assertEqual(len(store.about("מנסור", self.now + 60 * 86400)), 1)
        self.assertEqual(len(store.about("מנסור", self.now + 89 * 86400)), 1)
        self.assertEqual(store.about("מנסור", self.now + 92 * 86400), [])
        self.assertIsNotNone(store.remove(rec["id"], self.now + 60))
        self.assertEqual(store.about("מנסור", self.now + 120), [])


class ReplayTests(unittest.TestCase):
    """The owner's turns of 2026-10-20 10:54 and 21:21-21:23, through the v3 agent with stub models."""

    def setUp(self):
        self.table = {}
        self.understand = acts_for(self.table)
        self.writer = FakeModel(lambda user, kw: "כן, לפי מה שאמרת לי.")
        ec.V3.clear()
        ec.V3.update(write=self.writer, understand=self.understand, critic=None, escalate=None)
        case = {"id": "t", "source": "test", "date": DAY, "house": HOUSE, "time": "10:54:22", "alerts": [DOOR],
                "memory": {"vehicles": [MANSOUR]}, "message": {"text": SAID},
                "expect": {"intent": "x", "ideal": "x", "max_questions": 0}}
        self.world = ec.World(case, None, None)
        ec._local.world = self.world
        self.world.seed()
        self.addCleanup(self._cleanup)
        state = self.world.agent.memory.load(ec.CHAT)
        self.door = next(h for h, e in state.handles.items() if isinstance(e, dict) and e.get("ref") == DOOR["id"])
        # what the box's understanding returned at 10:54 (the turn log), and for the later questions
        self.table[SAID] = {"emotion": "neutral", "acts": [act(
            "person_mark", quote=SAID, camera="cam6", event=self.door, subject="מנסור החשמלאי",
            until_quote="ביומיים האחרונים", scope="house", command="alias", value="מנסור", verdict="normal",
            issue="ignored_memory", change="leaves", earlier=True)]}
        self.table[TODAY_Q] = {"emotion": "neutral", "acts": [act(
            "question_history", quote=TODAY_Q, camera="house", subject="מנסור החשמלאי", scope="house")]}
        self.table[YESTERDAY_Q] = {"emotion": "neutral", "acts": [act(
            "question_history", quote=YESTERDAY_Q, camera="house", subject="מנסור", scope="house",
            command="send_video")]}
        self.table[DATE_Q] = {"emotion": "neutral", "acts": [act(
            "question_history", quote=DATE_Q, camera="cam5", subject="מנסור החשמלאי", until_quote="19.10",
            scope="house", value="מי זה", verdict="normal", issue="wrong_fact", routine=True)]}

    def _cleanup(self):
        ec._local.world = None
        ec.V3.clear()

    def say(self, text, clock, agent=None):
        self.world.clock["now"] = at(clock) if " " not in clock else dt.datetime.strptime(
            clock, "%Y-%m-%d %H:%M:%S").timestamp()
        return (agent or self.world.agent).handle(text, ec.CHAT, ec.OWNER, None, False)

    def store(self):
        return os_.store_in(self.world.events.directory)

    def test_the_statement_is_kept_with_a_true_receipt_and_no_question(self):
        reply = self.say(SAID, "10:54:22")
        self.assertEqual(reply.text, "רשמתי: מנסור החשמלאי היה פה אתמול והיום (19.10–20.10), כולל ההתראה של "
                                     "09:37 בכניסה ראשית.")
        self.assertNotIn("?", reply.text)
        self.assertEqual(list(reply.buttons), [])
        self.assertEqual(self.writer.calls, [])                       # code wrote the receipt, not the writer
        self.assertEqual([(r.tool, r.status) for r in reply.receipts], [("owner_sighting", "done")])
        self.assertTrue(reply.undo_token)
        self.assertEqual(self.world.events.list_known(at("10:54:30")), [])        # no mark: alerts are unchanged
        [rec] = self.store().all(at("10:55:00"))
        self.assertEqual((rec["who"], rec["first_day"], rec["last_day"]), ("מנסור החשמלאי", "2026-10-19", "2026-10-20"))
        self.assertEqual(rec["words"], SAID)
        self.assertEqual([(e["alert_id"], e["camera"]) for e in rec["events"]], [(DOOR["id"], "ameer_v2_ch6")])
        undone = self.world.agent.undo_turn(ec.CHAT, reply.undo_token, ec.OWNER)
        self.assertIn("מחקתי", undone.text)
        self.assertEqual(self.store().all(at("10:56:00")), [])

    def told(self, task):
        lines = [x for x in task.split("\n") if x.startswith("- בעל הבית אמר לי")]
        self.assertEqual(len(lines), 1, task)
        return lines[0]

    def test_later_questions_are_answered_from_what_he_said(self):
        self.say(SAID, "10:54:22")
        for text, clock, asked in ((TODAY_Q, "21:21:43", "היום (20.10)"), (YESTERDAY_Q, "21:22:12", "אתמול (19.10)"),
                                   (DATE_Q, "21:23:21", "אתמול (19.10)")):
            self.writer.calls.clear()
            self.say(text, clock)
            task = self.writer.calls[-1]["user"]
            line = self.told(task)
            self.assertIn(SAID, line)
            self.assertIn("מנסור החשמלאי היה פה אתמול והיום (19.10–20.10)", line)
            self.assertIn("09:37", line)
            self.assertIn("כניסה ראשית", line)
            self.assertNotIn("ameer_v2", line)
            self.assertIn(f"{asked} בתוך הימים שהוא אמר", line, text)
            # his words come first; the plate reader is a side note, not the answer
            self.assertLess(task.index("- בעל הבית אמר לי"), task.index("- קורא הלוחיות"))
            self.assertNotIn("ענה מהשורה של קורא הלוחיות", task)
            self.assertIn("never contradict what he told you", task)

    def test_it_is_remembered_days_later_in_a_new_chat_after_a_restart(self):
        self.say(SAID, "10:54:22")
        question = "האם מנסור היה פה ב-19.10?"
        self.table[question] = {"emotion": "neutral", "acts": [act(
            "question_history", quote=question, camera="house", subject="מנסור", scope="house")]}
        fresh = AssistantV3(self.writer, self.world.registry, ChatMemory(os.path.join(self.world.root, ".chat2")),
                            ReceiptBook(os.path.join(self.world.root, ".receipts2"), now=lambda: self.world.clock["now"]),
                            self.world.services, understand_model=self.understand, critic_model=None,
                            now=lambda: self.world.clock["now"])
        self.writer.calls.clear()
        self.say(question, "2026-10-22 09:00:00", agent=fresh)
        line = self.told(self.writer.calls[-1]["user"])
        self.assertIn("מנסור החשמלאי היה פה", line)
        self.assertIn(" 19.10 בתוך הימים שהוא אמר", line)            # three days back: the date itself

    def test_a_day_he_did_not_speak_of_is_said_plainly(self):
        self.say(SAID, "10:54:22")
        question = "מנסור היה פה ב 15.10?"
        self.table[question] = {"emotion": "neutral", "acts": [act(
            "question_history", quote=question, camera="house", subject="מנסור", scope="house")]}
        self.say(question, "21:30:00")
        line = self.told(self.writer.calls[-1]["user"])
        self.assertIn("על 15.10 הוא לא אמר לי", line)

    def test_a_question_read_as_a_statement_saves_nothing(self):
        question = "האם מנסור היה פה אתמול?"
        self.table[question] = {"emotion": "neutral", "acts": [act(
            "person_mark", quote=question, subject="מנסור", until_quote="אתמול")]}
        reply = self.say(question, "10:58:00")
        self.assertEqual(self.store().all(at("10:58:30")), [])
        self.assertNotIn("עד איזו שעה", reply.text)
        self.assertEqual(list(reply.buttons), [])
        self.assertNotIn("owner_sighting", [r.tool for r in reply.receipts])

    def test_a_complaint_after_the_missed_statement_keeps_it_never_a_mark(self):
        # the box as it ran at 10:54: "עד איזו שעה הם עובדים?", nothing kept; 10:55 "אתה טיפש!!!!!!"
        state = self.world.agent.memory.load(ec.CHAT)
        state.add_turn("1", SAID, "עד איזו שעה הם עובדים?", [], [], at("10:54:22"))
        self.world.agent.memory.save(ec.CHAT, state)
        insult = "אתה טיפש!!!!!!"
        self.table[insult] = {"emotion": "angry", "acts": [act("complaint", quote=insult, issue="ignored_memory")]}
        reply = self.say(insult, "10:55:23")
        self.assertIn("owner_sighting", [r.tool for r in reply.receipts])
        self.assertEqual(self.world.events.list_known(at("10:55:30")), [])         # never "known people" for today
        [rec] = self.store().all(at("10:55:30"))
        self.assertEqual((rec["first_day"], rec["last_day"]), ("2026-10-19", "2026-10-20"))

    def test_what_do_you_remember_lists_it(self):
        self.say(SAID, "10:54:22")
        question = "מה אתה זוכר על מנסור?"
        self.table[question] = {"emotion": "neutral", "acts": [act(
            "question_memory", quote=question, subject="מנסור")]}
        self.writer.calls.clear()
        self.say(question, "11:10:00")
        self.assertIn("מנסור החשמלאי היה פה", self.writer.calls[-1]["user"])


if __name__ == "__main__":
    unittest.main()
