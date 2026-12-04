"""Day activity messages go out as the clip's video, like the alerts (owner, 2026-10-22: "the alert is sent as a photo
instead of video").

On 2026-10-21 the 🟡 alerts already waited for their clip and went out as one message (the video, the caption, the
buttons), but the daytime "⚪ פעילות" message of the same kind of look went out at once as a still photo, and its clip,
written a few seconds later, was never sent. Now a day message that carries a picture waits for the clip the same way
(OwnerAssistant.hold, at most VIDEO_WAIT_SEC) and falls back to the photo when the clip does not come."""
from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
import urllib.error
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import mock

import numpy as np

from home_guard_project.box import day_activity as da
from home_guard_project.box import inference
from home_guard_project.box import telegram_agent as ta
from home_guard_project.box import telegram_notify
from home_guard_project.box.alert_clips import encode_frame
from home_guard_project.box.feedback import AlertIndex
from home_guard_project.box.telegram_agent import OwnerAssistant
from home_guard_project.box.telegram_notify import TelegramConfig

CHAT = "-5"
DAY = dt.datetime(2026, 10, 21, 10, 54).timestamp()      # 10:54 local, daylight
PERGOLA, ENTRANCE = "ameer_v2_ch3", "ameer_v2_ch6"
NAMES = {PERGOLA: "הפרגולה", ENTRANCE: "כניסה ראשית"}
RING = {ENTRANCE: [PERGOLA]}
SETTINGS = {"owner_language": "he", "telegram_chat_ids": [CHAT]}
ENV = {"TELEGRAM_BOT_TOKEN": "T"}


def mins(n: float) -> float:
    return n * 60.0


class FakeTelegram:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.refuse_video = False
        self.refuse_all = False
        self._next = 700

    def post(self, token, method, fields, timeout=15.0):
        return self._answer(method, fields, None)

    def post_multipart(self, token, method, fields, files, timeout=20.0):
        if self.refuse_all or (method == "sendVideo" and self.refuse_video):
            raise urllib.error.URLError("refused")
        return self._answer(method, fields, files)

    def _answer(self, method, fields, files):
        self._next += 1
        self.calls.append({"method": method, "fields": dict(fields), "files": files})
        return {"ok": True, "result": {"message_id": self._next}}

    def methods(self) -> List[str]:
        return [c["method"] for c in self.calls]


class _Timer:
    made: list = []

    def __init__(self, delay, fn, args=()) -> None:
        self.delay, self.fn, self.args, self.daemon = delay, fn, args, False
        _Timer.made.append(self)

    def start(self) -> None:
        pass

    def fire(self) -> None:
        self.fn(*self.args)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.tg = FakeTelegram()
        for p in (mock.patch.multiple(telegram_notify, _http_post=self.tg.post,
                                      _http_post_multipart=self.tg.post_multipart),
                  mock.patch.object(ta.threading, "Timer", _Timer)):
            p.start()
            self.addCleanup(p.stop)
        _Timer.made = []
        self.clip = os.path.join(self.dir, "clip.mp4")
        with open(self.clip, "wb") as f:
            f.write(b"video-bytes")
        self.cfg = TelegramConfig(bot_token="T", chat_ids=[CHAT])
        self.index = AlertIndex(os.path.join(self.dir, "alert_index.json"))
        self.assistant = OwnerAssistant(cfg=self.cfg, index=self.index, mute=None, inbox=None, feedback_dir=self.dir)


class SendVideoTest(Base):
    """telegram_notify.send_video: the clip with the caption and the buttons; a chat it does not reach gets the
    photo instead, with the same caption and buttons."""

    def test_the_video_with_its_caption_buttons_quiet_and_thread(self) -> None:
        res = telegram_notify.send_video(self.cfg, self.clip, "⚪ פעילות", silent=True, reply_markup='{"k": 1}',
                                         reply_to={"chat_id": CHAT, "message_id": 41}, image=b"jpg")
        self.assertTrue(res["sent"])
        self.assertEqual(res["results"], [{"chat_id": CHAT, "ok": True, "message_id": 701, "video": True}])
        (call,) = self.tg.calls
        self.assertEqual(call["method"], "sendVideo")
        self.assertEqual(call["files"]["video"], ("clip.mp4", b"video-bytes", "video/mp4"))
        f = call["fields"]
        self.assertEqual((f["caption"], f["reply_markup"], f["disable_notification"], f["reply_to_message_id"],
                          f["supports_streaming"]), ("⚪ פעילות", '{"k": 1}', "true", "41", "true"))

    def test_a_refused_or_unreadable_video_falls_back_to_the_photo(self) -> None:
        self.tg.refuse_video = True
        res = telegram_notify.send_video(self.cfg, self.clip, "cap", silent=True, reply_markup="m", image=b"jpg")
        self.assertTrue(res["sent"])
        self.assertFalse(res["results"][0]["video"])
        self.assertEqual(self.tg.methods(), ["sendPhoto"])
        self.assertEqual((self.tg.calls[0]["fields"]["caption"], self.tg.calls[0]["fields"]["reply_markup"]),
                         ("cap", "m"))
        self.tg.refuse_video = False
        telegram_notify.send_video(self.cfg, self.clip + ".gone", "cap", image=b"jpg")
        self.assertEqual(self.tg.methods(), ["sendPhoto", "sendPhoto"])

    def test_never_raises_and_dry_run_sends_nothing(self) -> None:
        self.tg.refuse_all = True
        res = telegram_notify.send_video(self.cfg, self.clip, "cap", image=b"jpg")
        self.assertFalse(res["sent"])
        self.tg.refuse_all = False
        dry = TelegramConfig(bot_token="T", chat_ids=[CHAT], dry_run=True)
        self.assertFalse(telegram_notify.send_video(dry, self.clip, "cap")["sent"])
        self.assertEqual(self.tg.calls, [])


class AssistantHoldTest(Base):
    """OwnerAssistant.hold: any message that waits for its clip; release / the timer sends it once."""

    def test_the_clip_releases_it_once_and_the_timer_finds_nothing(self) -> None:
        got: List[str] = []
        self.assertTrue(self.assistant.hold("k1", lambda video: got.append(video) or {"sent": True}))
        (timer,) = _Timer.made
        self.assertEqual(timer.delay, ta.VIDEO_WAIT_SEC)
        self.assertEqual(self.assistant.release("k1", self.clip), {"sent": True})
        timer.fire()
        self.assertEqual(got, [self.clip])
        self.assertIsNone(self.assistant.release("k1", self.clip))

    def test_no_clip_in_time_sends_it_without_one(self) -> None:
        got: List[str] = []
        self.assistant.hold("k1", lambda video: got.append(video) or {"sent": True})
        _Timer.made[0].fire()
        self.assertEqual(got, [""])
        self.assertIsNone(self.assistant.release("k1", ""))             # nothing held, no clip: nothing
        self.assertFalse(self.assistant.release("k1", self.clip)["sent"])   # its message is not in the index
        self.assertIsNone(self.assistant.release("k1", self.clip))      # one late try only
        self.assertIsNone(self.assistant.release("never", self.clip))
        self.assertEqual(self.tg.calls, [])

    def test_not_held_in_dry_run_twice_or_without_a_key(self) -> None:
        send = lambda video: {"sent": True}  # noqa: E731
        self.assertFalse(self.assistant.hold("", send))
        self.assertTrue(self.assistant.hold("k1", send))
        self.assertFalse(self.assistant.hold("k1", send))
        self.assertFalse(self.assistant.update_held("k1", "new text"))   # only an alert's text is rewritten
        dry = OwnerAssistant(cfg=TelegramConfig(bot_token="T", chat_ids=[CHAT], dry_run=True), index=self.index,
                             mute=None, inbox=None, feedback_dir=self.dir)
        self.assertFalse(dry.hold("k2", send))

    def test_a_failing_send_never_raises(self) -> None:
        def boom(video: str) -> Dict[str, Any]:
            raise RuntimeError("boom")

        self.assistant.hold("k1", boom)
        self.assertFalse(self.assistant.release("k1", self.clip)["sent"])


class DayLineAsVideoTest(Base):
    """inference._day_activity_look with the assistant: the message waits for the clip and goes out as the video."""

    def setUp(self) -> None:
        super().setUp()
        self.s = da.DayActivity(os.path.join(self.dir, "day_activity.json"), neighbours=RING,
                                names=lambda c: NAMES.get(c, c), lang="he", is_dark=lambda ts: False,
                                now=lambda: DAY)
        self.notes: List[Any] = []
        self.assistant.note_line = lambda *a: self.notes.append(a)
        for p in (mock.patch.object(inference, "DAY_ACTIVITY", self.s), mock.patch.object(inference, "EVENTS", None),
                  mock.patch.object(inference, "camera_display", lambda c, lang: NAMES.get(c, c)),
                  mock.patch.object(inference, "owner_guard", lambda t, c, l: t),
                  mock.patch.object(inference, "frame_to_jpeg_bytes", lambda frame: b"jpg")):
            p.start()
            self.addCleanup(p.stop)

    def look(self, camera: str = PERGOLA, ts: float = DAY, alert_id: str = "ch3_a1", people: int = 1,
             assistant: Any = "default", frames: Optional[list] = None, job: Any = "default"
             ) -> Optional[Dict[str, Any]]:
        event = SimpleNamespace(notify=False, reason="normal: kept in the event, not sent")
        job = SimpleNamespace(snapshot=object(), track_boxes=None) if job == "default" else job
        return inference._day_activity_look(camera, ts, "normal", people, "A worker carries a ladder",
                                            "עובד נושא סולם", event, {"on": "mine"}, ("person",), job,
                                            [object()] if frames is None else frames, alert_id, "he", SETTINGS, ENV,
                                            self.assistant if assistant == "default" else assistant)

    def test_the_question_waits_for_the_clip_and_goes_out_as_the_video(self) -> None:
        out = self.look()
        self.assertEqual((out["action"], out.get("held")), (da.ASK, True))
        self.assertEqual(self.tg.calls, [])                       # nothing yet: it waits for its clip
        self.assertEqual(self.s.threads[0].messages, [])
        res = self.assistant.release("ch3_a1", self.clip)
        self.assertTrue(res["sent"])
        (call,) = self.tg.calls
        self.assertEqual(call["method"], "sendVideo")
        f = call["fields"]
        self.assertTrue(f["caption"].startswith("⚪ פעילות · הפרגולה · 10:54"))
        self.assertTrue(f["caption"].endswith("להמשיך לעדכן אותך על זה היום?"))
        self.assertIn("da:y:", f["reply_markup"])
        self.assertEqual(f["disable_notification"], "true")
        thread = self.s.threads[0]
        self.assertEqual((thread.messages[0]["message_id"], thread.messages[0]["kind"]), (701, da.ASK))
        self.assertEqual(thread.asked_at, DAY)
        self.assertEqual(self.index.lookup(CHAT, 701)["day_thread"], thread.id)
        self.assertEqual(self.notes[0][0], PERGOLA)
        self.assertTrue(out["sent"])

    def test_no_clip_in_time_sends_the_photo_as_before(self) -> None:
        self.look()
        _Timer.made[0].fire()
        self.assertEqual(self.tg.methods(), ["sendPhoto"])
        self.assertEqual(self.s.threads[0].messages[0]["message_id"], 701)
        # Owner, 2026-10-22: "never a photo alone": the clip still follows, as a quiet reply under the photo.
        self.assertTrue(self.assistant.release("ch3_a1", self.clip)["sent"])
        self.assertEqual(self.tg.methods(), ["sendPhoto", "sendVideo"])
        f = self.tg.calls[1]["fields"]
        self.assertEqual((f["reply_to_message_id"], f["disable_notification"]), ("701", "true"))
        self.assertEqual(len(self.s.threads[0].messages), 1)            # the thread still answers to the photo

    def test_a_neighbour_camera_while_the_question_waits_is_not_asked_twice(self) -> None:
        self.look()
        again = self.look(camera=ENTRANCE, ts=DAY + 20, alert_id="ch6_a2")
        self.assertEqual(again["action"], da.QUIET)
        self.assertEqual(len(_Timer.made), 1)
        self.assistant.release("ch3_a1", self.clip)
        self.assertEqual(self.tg.methods(), ["sendVideo"])

    def test_a_question_that_was_not_delivered_is_asked_on_the_next_event(self) -> None:
        self.look()
        self.tg.refuse_all = True
        self.assistant.release("ch3_a1", self.clip)
        self.assertEqual(self.s.threads[0].asked_at, 0.0)
        self.tg.refuse_all = False
        again = self.look(camera=ENTRANCE, ts=DAY + 20, alert_id="ch6_a2")
        self.assertEqual(again["action"], da.ASK)

    def test_a_followed_came_back_update_is_a_video_reply_in_the_thread(self) -> None:
        self.look()
        self.assistant.release("ch3_a1", self.clip)
        self.s.set_follow(self.s.threads[0].id, True)
        self.s.tick(DAY + mins(25))
        out = self.look(ts=DAY + mins(40), alert_id="ch3_a3")
        self.assertEqual(out["action"], da.CAME_BACK)
        self.assistant.release("ch3_a3", self.clip)
        call = self.tg.calls[-1]
        self.assertEqual(call["method"], "sendVideo")
        self.assertEqual(call["fields"]["reply_to_message_id"], "701")
        self.assertTrue(call["fields"]["caption"].startswith("⚪ אדם בפרגולה חזר"))
        self.assertEqual(self.s.threads[0].messages[-1]["kind"], da.CAME_BACK)

    def test_a_long_text_is_cut_to_the_caption_limit(self) -> None:
        with mock.patch.object(inference, "_day_scene", lambda *a: "x" * 2000):
            self.look()
        self.assistant.release("ch3_a1", self.clip)
        self.assertEqual(len(self.tg.calls[0]["fields"]["caption"]), ta.CAPTION_LIMIT)

    def test_without_a_picture_or_an_assistant_it_goes_out_at_once(self) -> None:
        out = self.look(frames=[], job=None)
        self.assertTrue(out["sent"])
        self.assertEqual(self.tg.methods(), ["sendMessage"])
        self.assertEqual(_Timer.made, [])
        self.look(camera=ENTRANCE, ts=DAY + mins(60), alert_id="ch6_a8", job=None)      # no clip job: no clip
        self.assertEqual((self.tg.methods()[-1], _Timer.made), ("sendPhoto", []))
        bare = SimpleNamespace(index=self.index, note_line=lambda *a: None)      # no hold: the direct photo
        out = self.look(camera=ENTRANCE, ts=DAY + mins(30), alert_id="ch6_a9", assistant=bare)
        self.assertEqual(self.tg.methods()[-1], "sendPhoto")


class OnTheWayTest(unittest.TestCase):
    """The store: a line waiting for its video holds back its twin, until it is sent or not sent."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s = da.DayActivity(os.path.join(tmp.name, "d.json"), names=lambda c: c, lang="he",
                                is_dark=lambda ts: False, now=lambda: DAY)

    def test_more_people_on_its_way_is_not_said_twice(self) -> None:
        first = self.s.look(PERGOLA, DAY, 1, "a worker", "a1")
        tid = first.thread["id"]
        self.s.sent(tid, da.ASK, 1, DAY, CHAT, 701)
        self.s.set_follow(tid, True)
        more = self.s.look(PERGOLA, DAY + 60, 3, "three workers", "a2")
        self.assertEqual(more.action, da.MORE)
        self.s.on_way(tid, da.MORE, DAY + 60)
        self.assertEqual(self.s.look(PERGOLA, DAY + 90, 3, "three workers", "a3").action, da.QUIET)
        self.s.not_sent(tid)
        self.assertEqual(self.s.look(PERGOLA, DAY + 120, 3, "three workers", "a4").action, da.MORE)

    def test_a_line_that_never_resolved_stops_holding_back(self) -> None:
        tid = self.s.look(PERGOLA, DAY, 1, "a worker", "a1").thread["id"]
        self.s.on_way(tid, da.ASK, DAY)
        self.assertEqual(self.s.look(PERGOLA, DAY + 30, 1, "a worker", "a2").action, da.QUIET)
        self.assertEqual(self.s.look(PERGOLA, DAY + da.ON_WAY_SEC + 1, 1, "a worker", "a3").action, da.ASK)


class ClipJobReleasesTheDayLineTest(unittest.TestCase):
    """The clip job of a kept-quiet look whose day message waits: the clip releases it (no reply video otherwise)."""

    def _save(self, alert: dict, write: Any = None) -> List[Any]:
        calls: List[Any] = []

        class Assistant:
            def release(self, alert_id, clip_path, silent=True):
                calls.append(("release", alert_id, clip_path))
                return {"sent": True}

            def send_clip(self, alert_id, clip_path, silent=False):
                calls.append(("send_clip", alert_id, clip_path))
                return {"sent": True}

        job = inference.AlertJob(camera="pergola", stem="pergola_100_alert", ts=100.0, labels=["person"], alert=alert)
        job.ready.set()
        frames = [(100.0 + i * 0.2, encode_frame(np.zeros((48, 64, 3), dtype=np.uint8))) for i in range(5)]
        failed = (mock.patch("home_guard_project.box.alert_clips.write_alert_clip", return_value=None)
                  if write == "fail" else mock.patch.object(inference, "_write_clip_tracks"))
        with tempfile.TemporaryDirectory() as tmp, failed, \
                mock.patch("home_guard_project.box.alert_clips._to_h264", return_value=False):
            inference._save_clip(job, frames, os.path.join(tmp, "p"), os.path.join(tmp, "t"), Assistant())
            self.paths_existed = [os.path.isfile(c[2]) for c in calls if c[2]]
        return calls

    def quiet(self, held: bool) -> dict:
        return {"summary": "a worker", "alert_command": "[none]", "labels": ["person"], "sent": False,
                "dispatch": {"sent": False, "reason": "normal: kept in the event"},
                "day_activity": {"action": da.ASK, "held": held}}

    def test_a_held_day_line_is_released_with_the_clip(self) -> None:
        calls = self._save(self.quiet(True))
        self.assertEqual([(c[0], c[1]) for c in calls], [("release", "pergola_100_alert")])
        self.assertTrue(calls[0][2].endswith("pergola_100_alert.mp4"))
        self.assertEqual(self.paths_existed, [True])

    def test_a_clip_that_failed_to_write_still_releases_it(self) -> None:
        calls = self._save(self.quiet(True), write="fail")
        self.assertEqual(calls, [("release", "pergola_100_alert", "")])

    def test_nothing_for_a_quiet_look_without_a_held_line(self) -> None:
        self.assertEqual(self._save(self.quiet(False)), [])
        self.assertEqual(self._save({**self.quiet(False), "day_activity": None}), [])


if __name__ == "__main__":
    unittest.main()
