"""A camera that does not answer never holds up the box's start (live 2026-10-11 16:34: after a power cut the recorder
pinged but served nothing; every reader waited 30 s to connect inside its constructor, 5 cameras x 2 streams, and the
owner's Telegram assistant, started after the readers, did not answer for over ten minutes)."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from home_guard_project.data_collection import config, streams


class _HangingCapture:
    """cv2.VideoCapture of a recorder that is up but serves nothing: the open blocks until released."""

    def __init__(self, gate: threading.Event) -> None:
        gate.wait(5)

    def set(self, *_a) -> bool:
        return True

    def isOpened(self) -> bool:
        return False

    def read(self):
        return False, None

    def release(self) -> None:
        pass


class StreamStartTest(unittest.TestCase):
    def test_readers_are_made_at_once_and_connect_on_their_own_thread(self) -> None:
        cfg = config.Config()
        gate = threading.Event()
        opened = []

        def capture(src, *_a):
            opened.append(threading.current_thread() is not threading.main_thread())
            return _HangingCapture(gate)

        readers = []
        with mock.patch.object(streams.cv2, "VideoCapture", capture):
            t0 = time.monotonic()
            for cls in (streams.SubStreamThread, streams.MainStreamThread):
                for name in ("ch1", "ch2", "ch3"):
                    readers.append(cls(cfg, f"rtsp://10.0.0.9/{name}", name=name))
            made = time.monotonic() - t0
            try:
                self.assertLess(made, 1.0)                       # 6 readers, none waited for its camera
                deadline = time.monotonic() + 3
                while len(opened) < len(readers) and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertEqual(len(opened), len(readers))      # each is connecting...
                self.assertTrue(all(opened))                     # ...on its own thread
                self.assertFalse(any(r.is_opened() for r in readers if hasattr(r, "is_opened")))
            finally:
                gate.set()
                for r in readers:
                    r.release()


class _Counting:
    """A main stream that always has a frame: counts decodes (grab) and conversions (retrieve)."""

    def __init__(self, src, api=None, params=()) -> None:
        self.params, self.grabs, self.retrieves = list(params), 0, 0

    def set(self, *_a) -> bool:
        return True

    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        self.grabs += 1
        time.sleep(0.002)
        return True

    def retrieve(self):
        import numpy as np
        self.retrieves += 1
        return True, np.zeros((8, 8, 3), np.uint8)

    def release(self) -> None:
        pass


class MainStreamLoadTest(unittest.TestCase):
    """11.10: five 2592x1520 main streams decoded and converted in full held the box at 100% CPU, and the Eye's
    crops came out smeared (ghost people). Every frame is decoded, only the stored ones are converted, on the
    graphics chip when there is one."""

    def test_only_stored_frames_are_converted_and_the_chip_is_asked_for(self) -> None:
        cfg = config.Config()
        cfg.MAIN_STORE_FPS = 5.0
        made = []

        def capture(*a):
            made.append(_Counting(*a))
            return made[-1]

        with mock.patch.object(streams.cv2, "VideoCapture", capture):
            reader = streams.MainStreamThread(cfg, "rtsp://10.0.0.9/main", name="ch3")
            time.sleep(0.6)
            reader.release()
        cap = made[0]
        self.assertGreater(cap.grabs, 50)
        self.assertLessEqual(cap.retrieves, 5)                 # ~5 a second, not every decoded frame
        self.assertGreaterEqual(cap.retrieves, 2)
        self.assertEqual(len(reader.buf), cap.retrieves)
        pairs = dict(zip(cap.params[::2], cap.params[1::2]))
        self.assertEqual(pairs.get(streams.cv2.CAP_PROP_HW_ACCELERATION), streams.cv2.VIDEO_ACCELERATION_ANY)
        self.assertEqual(pairs.get(streams.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC), int(cfg.OPEN_TIMEOUT_MSEC))


class _Decoder:
    """A main stream that opens; whether it gives frames depends on the decoder asked for and on the test."""

    def __init__(self, gives, src, api=None, params=()) -> None:
        pairs = dict(zip(params[::2], params[1::2]))
        self.chip = pairs.get(streams.cv2.CAP_PROP_HW_ACCELERATION) != streams.cv2.VIDEO_ACCELERATION_NONE
        self.gives = gives

    def set(self, *_a) -> bool:
        return True

    def isOpened(self) -> bool:
        return True

    def grab(self) -> bool:
        time.sleep(0.002)
        return bool(self.gives(self.chip))

    def retrieve(self):
        import numpy as np
        return True, np.zeros((8, 8, 3), np.uint8)

    def release(self) -> None:
        pass


class ChipGivesNoPicturesTest(unittest.TestCase):
    """2026-12-04: the Intel chip opened the 1920x1080 main streams of cameras 2, 5 and 8 and gave no frame at all, so
    the Eye never had a close-up there. Such a reader decodes in software; one whose chip works never does."""

    def _run(self, gives, seconds=1.0, until=None, software=("all",), name="ch2"):
        cfg = config.Config()
        cfg.MAIN_SOFTWARE_CAMERAS = software
        cfg.FREEZE_RECONNECT_AFTER_SEC, cfg.RECONNECT_BACKOFF_START, cfg.RECONNECT_BACKOFF_MAX = 0.05, 0.01, 0.01
        made = []

        def capture(*a):
            made.append(_Decoder(gives, *a))
            return made[-1]

        with mock.patch.object(streams.cv2, "VideoCapture", capture):
            reader = streams.MainStreamThread(cfg, "rtsp://admin:s3cret@10.0.0.9/main", name=name)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and not (until and until(reader, made)):
                time.sleep(0.01)
            reader.release()
        return reader, made

    def test_a_chip_that_gives_nothing_is_replaced_by_software(self) -> None:
        with self.assertLogs(streams.log, "WARNING") as logs:
            reader, made = self._run(lambda chip: not chip, 3.0, until=lambda r, m: len(r.buf) >= 1)
        self.assertGreaterEqual(len(reader.buf), 1)
        self.assertEqual([c.chip for c in made], [True, True, False])     # two tries on the chip, then software
        self.assertIn("ch2", logs.output[0])
        self.assertNotIn("s3cret", " ".join(logs.output))

    def test_a_camera_whose_chip_works_stays_on_it_through_an_outage(self) -> None:
        t0 = time.monotonic()
        _, made = self._run(lambda chip: time.monotonic() - t0 < 0.2, 1.0)
        self.assertGreater(len(made), 3)
        self.assertTrue(all(c.chip for c in made))

    def test_only_the_cameras_named_in_the_settings_may_use_software(self) -> None:
        _, made = self._run(lambda chip: not chip, 1.0, software=("ch8",), name="house_ch2")
        self.assertGreater(len(made), 3)
        self.assertTrue(all(c.chip for c in made))
        reader, _ = self._run(lambda chip: not chip, 3.0, until=lambda r, m: len(r.buf) >= 1, software=("ch8",), name="house_ch8")
        self.assertGreaterEqual(len(reader.buf), 1)
        self.assertEqual(config._names("none"), ())
        self.assertEqual(config._names(["ch8"]), ("ch8",))
        self.assertEqual(config._names("all"), ("all",))

    def test_when_software_gives_nothing_either_the_camera_is_at_fault_and_the_chip_is_tried_again(self) -> None:
        _, made = self._run(lambda chip: False, 2.0, until=lambda r, m: len(m) >= 5)
        self.assertEqual([c.chip for c in made[:5]], [True, True, False, True, True])


if __name__ == "__main__":
    unittest.main()
