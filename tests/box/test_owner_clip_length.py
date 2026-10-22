"""The owner's video: from 3 s before the trigger until the person left the view, at most 15 s (owner, 2026-10-22).

Before, every alert and day video was the AI's own window (4 s before, 6 s after the trigger), so a person still
walking at its end was cut off. The AI's window, its crop and the saved clips stay exactly as they were (the crop the
AI sees is the training crop, VLM crop parity); only the video Telegram gets is the owner's longer window."""
from __future__ import annotations

import os
import tempfile
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple
from unittest import mock

import cv2
import numpy as np

from home_guard_project.box import alert_clips as ac
from home_guard_project.box import inference
from home_guard_project.box import tracker as tr
from home_guard_project.data_collection.streams import SubStreamThread

T = 1_800_000_000.0          # the trigger


def frame(value: int = 0) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


def frames_between(t0: float, t1: float, fps: float = 5.0) -> List[Tuple[float, np.ndarray]]:
    n = int(round((t1 - t0) * fps))
    return [(t0 + i / fps, frame(i % 250)) for i in range(n + 1)]


class OwnerClipEndTest(unittest.TestCase):
    """alert_clips.owner_clip_end: when the owner's video ends, or None while the person is still there."""

    def end(self, now: float, last_person: Optional[float], last_look: Optional[float]) -> Optional[float]:
        return ac.owner_clip_end(T, T + ac.POST_SECONDS, now, last_person, last_look)

    def test_the_numbers(self) -> None:
        self.assertEqual((ac.OWNER_PRE_SEC, ac.OWNER_MAX_SEC, ac.OWNER_GONE_SEC), (3.0, 15.0, 2.0))

    def test_still_in_view_waits(self) -> None:
        self.assertIsNone(self.end(T + 7, T + 6.8, T + 7))
        self.assertIsNone(self.end(T + 7, T + 5.5, T + 7))      # 1.5 s without them: not gone yet

    def test_gone_two_seconds_ends_there(self) -> None:
        self.assertEqual(self.end(T + 10, T + 8, T + 10.2), T + 10)

    def test_never_shorter_than_the_ai_window(self) -> None:
        self.assertEqual(self.end(T + 6, T + 1, T + 6), T + ac.POST_SECONDS)

    def test_at_most_15_seconds_from_3_before(self) -> None:
        self.assertEqual(self.end(T + 12, T + 12, T + 12), T + 12)
        self.assertEqual(self.end(T + 13, T + 11, T + 13.5), T + 12)

    def test_no_person_or_no_tracker_keeps_the_ai_window_end(self) -> None:
        self.assertEqual(self.end(T + 6, None, None), T + ac.POST_SECONDS)
        self.assertEqual(self.end(T + 6, T - 20, T + 6), T + ac.POST_SECONDS)


class TrackerPeopleSeenTest(unittest.TestCase):
    def test_the_last_person_and_the_last_look(self) -> None:
        t = tr.CameraTracker("door")
        self.assertEqual(t.people_seen(T - 3), (None, None))
        for i in range(6):
            t.update(T + i * 0.5, [(0, 0.9, 0.4 + i * 0.01, 0.4, 0.46 + i * 0.01, 0.8)])
        t.update(T + 4.0, [(2, 0.9, 0.1, 0.5, 0.3, 0.7)])             # a car only
        t.update(T + 5.0, [])
        self.assertEqual(t.people_seen(T - 3), (T + 2.5, T + 5.0))
        self.assertEqual(t.people_seen(T + 3), (None, T + 5.0))
        reg = tr.TrackerRegistry(scene_map_loader=lambda c: None)
        reg.update("door", T, [(0, 0.9, 0.4, 0.4, 0.46, 0.8)])
        self.assertEqual(reg.people_seen("door", T - 3), (T, T))


class SubStreamRangeTest(unittest.TestCase):
    def test_frames_between_two_times_with_their_times(self) -> None:
        sub = object.__new__(SubStreamThread)
        sub.buf_lock = threading.Lock()
        sub.buf = deque()
        for i in range(10):
            ok, enc = cv2.imencode(".jpg", frame(i * 20))
            sub.buf.append((T + i, enc.tobytes()))
        got = sub.get_frames_between(T + 2, T + 4.5)
        self.assertEqual([ts for ts, _ in got], [T + 2, T + 3, T + 4])
        self.assertEqual(got[0][1].shape, (48, 64, 3))
        self.assertEqual(sub.get_frames_between(T + 20, T + 30), [])


class _Sub:
    def __init__(self, frames: List[Tuple[float, np.ndarray]]) -> None:
        self.frames = frames
        self.asked: List[Tuple[float, float]] = []

    def get_frames_between(self, t0: float, t1: float) -> List[Tuple[float, np.ndarray]]:
        self.asked.append((t0, t1))
        return [(ts, f) for ts, f in self.frames if t0 <= ts <= t1]


class _Trackers:
    def __init__(self, seen) -> None:
        self.seen = seen               # now -> (last_person, last_look)

    def people_seen(self, camera: str, t0: float):
        return self.seen(self.now[0])


class OwnerFramesTest(unittest.TestCase):
    """inference._owner_frames: the AI's clip from 3 s before the trigger, then the stream's frames after it."""

    def run_it(self, seen, sub_frames, clip=None) -> Tuple[Optional[list], list, list]:
        now = [T + ac.POST_SECONDS]
        trackers = _Trackers(seen)
        trackers.now = now
        sleeps: List[float] = []

        def sleep(sec: float) -> None:
            sleeps.append(sec)
            now[0] += sec

        sub = _Sub(sub_frames)
        job = inference.AlertJob(camera="door", stem="door_x", ts=T, labels=["person"])
        clip = frames_between(T - ac.PRE_SECONDS, T + ac.POST_SECONDS) if clip is None else clip
        got = inference._owner_frames(job, clip, sub, trackers, clock=lambda: now[0], sleep=sleep)
        return got, sleeps, sub.asked

    def test_walks_on_after_the_ai_window_until_gone(self) -> None:
        # in view until T+8.5; the detector looks every 0.5 s
        seen = lambda now: (min(now, T + 8.5), now)   # noqa: E731
        got, sleeps, asked = self.run_it(seen, frames_between(T, T + 14))
        times = [ts for ts, _ in got]
        self.assertAlmostEqual(times[0], T - 3.0)
        self.assertAlmostEqual(times[-1], T + 10.4, places=5)
        self.assertTrue(all(b > a for a, b in zip(times, times[1:])))
        self.assertTrue(sleeps)
        self.assertEqual(asked[-1][1], T + 10.5)

    def test_someone_who_stays_is_cut_at_15_seconds(self) -> None:
        got, _, _ = self.run_it(lambda now: (now, now), frames_between(T, T + 20))
        self.assertAlmostEqual(got[-1][0], T + 12.0)
        self.assertLessEqual(got[-1][0] - got[0][0], ac.OWNER_MAX_SEC)

    def test_gone_inside_the_ai_window_is_the_ai_window_from_3_before(self) -> None:
        got, sleeps, asked = self.run_it(lambda now: (T + 1, now), frames_between(T, T + 14))
        self.assertAlmostEqual(got[0][0], T - 3.0)
        self.assertAlmostEqual(got[-1][0], T + ac.POST_SECONDS)
        self.assertEqual((sleeps, asked), ([], []))

    def test_without_a_stream_or_a_tracker_none(self) -> None:
        job = inference.AlertJob(camera="door", stem="door_x", ts=T, labels=["person"])
        clip = frames_between(T - 4, T + 6)
        self.assertIsNone(inference._owner_frames(job, clip, None, _Trackers(lambda now: (now, now))))
        self.assertIsNone(inference._owner_frames(job, clip, SimpleNamespace(), None))

    def test_never_raises(self) -> None:
        def boom(now):
            raise RuntimeError("tracker gone")

        got, _, _ = self.run_it(boom, frames_between(T, T + 14))
        self.assertIsNone(got)


class SaveClipSendsTheOwnersVideoTest(unittest.TestCase):
    """_save_clip: the saved clips are the AI's window as before; Telegram gets the owner's longer video."""

    def test_the_longer_video_goes_to_telegram_and_the_saved_clip_is_unchanged(self) -> None:
        sent: List[Any] = []

        class Assistant:
            def send_clip(self, alert_id, clip_path, silent=False):
                cap = cv2.VideoCapture(clip_path)
                sent.append((alert_id, clip_path, os.path.isfile(clip_path), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
                cap.release()
                return {"sent": True}

        delivered = {"channel": "telegram", "telegram": {"telegram": {"sent": True, "results": [{"ok": True}]}}}
        job = inference.AlertJob(camera="door", stem="door_100_alert", ts=T, labels=["person"], clip_fps=5.0,
                                 alert={"summary": "a person", "alert_command": "[send_message]",
                                        "labels": ["person"], "dispatch": delivered})
        job.ready.set()
        clip = frames_between(T - 4, T + 6)
        owner = frames_between(T - 3, T + 12)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(inference, "_owner_frames", return_value=owner) as made, \
                mock.patch("home_guard_project.box.alert_clips._to_h264", return_value=False):
            production = os.path.join(tmp, "production_multi")
            inference._save_clip(job, clip, production, os.path.join(tmp, "dataset_multi"), Assistant(),
                                 sub_cap="sub", trackers="trackers")
            (alert_id, path, existed, count), = sent
            self.assertEqual(alert_id, "door_100_alert")
            self.assertTrue(existed)
            self.assertFalse(os.path.normcase(path).startswith(os.path.normcase(tmp)))   # not a saved clip
            self.assertEqual(count, len(owner))
            self.assertFalse(os.path.exists(path))                     # a temporary file, gone after sending
            self.assertEqual(made.call_args.args[2:4], ("sub", "trackers"))
            (meta,) = [os.path.join(d, n) for d, _, ns in os.walk(production) for n in ns if n.endswith(".meta.json")]
            import json

            with open(meta, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["frames_written"], len(clip))   # the AI's window, as before

    def test_no_owner_window_sends_the_saved_clip_as_before(self) -> None:
        sent: List[Any] = []

        class Assistant:
            def release(self, alert_id, clip_path, silent=True):
                sent.append((alert_id, clip_path, silent))
                return {"sent": True}

        job = inference.AlertJob(camera="door", stem="door_100_alert", ts=T, labels=["person"],
                                 alert={"summary": "a worker", "alert_command": "[none]", "labels": ["person"],
                                        "dispatch": {"sent": False}, "day_activity": {"held": True}})
        job.ready.set()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(inference, "_owner_frames", return_value=None), \
                mock.patch("home_guard_project.box.alert_clips._to_h264", return_value=False):
            production = os.path.join(tmp, "p")
            inference._save_clip(job, frames_between(T - 4, T + 6), production, os.path.join(tmp, "t"),
                                 Assistant(), sub_cap="sub", trackers="trackers")
        (alert_id, path, silent), = sent
        self.assertTrue(path.startswith(production) and path.endswith("door_100_alert.mp4"))
        self.assertTrue(silent)


class WriteVideoTest(unittest.TestCase):
    def test_writes_the_frames_and_never_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("home_guard_project.box.alert_clips._to_h264", return_value=False):
            path = os.path.join(tmp, "v.mp4")
            self.assertTrue(ac.write_video(path, frames_between(T, T + 2), 5.0))
            cap = cv2.VideoCapture(path)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 11)
            cap.release()
            self.assertFalse(ac.write_video(os.path.join(tmp, "e.mp4"), [], 5.0))
            self.assertFalse(ac.write_video(os.path.join(tmp, "missing", "dir", "x.mp4"), [(T, None)], 5.0))


if __name__ == "__main__":
    unittest.main()
