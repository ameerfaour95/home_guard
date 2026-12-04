"""Shared, masked RTSP readers for collection and inference."""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

if __package__:
    from .config import Config
    from .zones import ZoneMask
else:
    from config import Config
    from zones import ZoneMask

log = logging.getLogger(__name__)


@dataclass
class _MaskFailState:
    """Per-reader memory for :func:`_masked_or_none`: who is reading, and whether it already warned."""

    label: str
    warned: bool = False


def _masked_or_none(mask: ZoneMask, frame: np.ndarray, state: _MaskFailState) -> Optional[np.ndarray]:
    """The frame with the watch zone applied, or None when masking fails.

    A failed mask drops the frame (the caller skips it): the unmasked picture
    is never stored or published, and the reader thread keeps running. The
    first failure per reader is logged; repeats are silent.
    """
    try:
        return mask.apply(frame)
    except Exception as exc:  # noqa: BLE001 - any mask failure must cost one frame, not the reader thread
        if not state.warned:
            state.warned = True
            log.warning("%s: watch zone could not be applied (%s); frame dropped", state.label, exc)
        return None


class SubStreamThread:
    """
    Read sub-stream RTSP continuously, keep JPEG-compressed frames at
    STORE_FPS in a rolling buffer.  ``latest_frame`` is kept as raw numpy
    for YOLO detection; the buffer stores JPEG bytes to save ~10-20x RAM
    compared to raw ndarrays.

    If ``cfg.STORE_SIZE`` is *None* the native camera resolution is kept;
    otherwise frames are resized before buffering.
    """

    _BUF_JPEG_QUALITY = 92

    def __init__(self, cfg: Config, src: str, mask: Optional[ZoneMask] = None, name: str = ""):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", cfg.OPENCV_FFMPEG_CAPTURE_OPTIONS)
        self.cfg = cfg
        self.src = src
        self.mask = mask or ZoneMask(None)   # blacks out everything outside the camera's watch zone
        self._mask_state = _MaskFailState(f"{name} sub-stream".strip())   # name only: src holds the password
        self.capture: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self.buf: deque[Tuple[float, bytes]] = deque()
        self.buf_lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.running = True
        self.last_frame_ts = 0.0
        self.reconnect_backoff = float(cfg.RECONNECT_BACKOFF_START)
        self.store_interval = 1.0 / max(1e-6, float(cfg.STORE_FPS))
        self.last_store_ts = 0.0
        self.keep_seconds = float(cfg.CLIP_SECONDS) + float(cfg.POST_ROLL_SEC) + 2.0
        self._jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._BUF_JPEG_QUALITY]
        # The camera is opened on the reader's own thread: one that does not answer (a recorder still booting after
        # a power cut) must not hold up the box's start; the owner's assistant starts after the readers (2026-10-11).
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    # â”€â”€ internal â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _open_capture(self) -> None:
        with self.lock:
            if self.capture is not None:
                try:
                    self.capture.release()
                except Exception:
                    pass
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            try:
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(self.cfg.OPEN_TIMEOUT_MSEC))
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(self.cfg.READ_TIMEOUT_MSEC))
            except Exception:
                pass
            self.capture = cap
            self.last_frame_ts = time.time()

    def _reconnect(self) -> None:
        time.sleep(self.reconnect_backoff)
        self.reconnect_backoff = min(
            self.reconnect_backoff * 1.5,
            float(self.cfg.RECONNECT_BACKOFF_MAX),
        )
        self._open_capture()

    def _reader(self) -> None:
        store_size = self.cfg.STORE_SIZE
        self._open_capture()
        while self.running:
            with self.lock:
                cap = self.capture
            if cap is None or not cap.isOpened():
                self._reconnect()
                continue

            ret, frame = cap.read()
            now = time.time()

            if not ret or frame is None:
                if now - self.last_frame_ts > float(self.cfg.FREEZE_RECONNECT_AFTER_SEC):
                    self._reconnect()
                else:
                    time.sleep(0.01)
                continue

            self.last_frame_ts = now
            self.reconnect_backoff = float(self.cfg.RECONNECT_BACKOFF_START)

            if (now - self.last_store_ts) < self.store_interval:
                continue
            self.last_store_ts = now
            # Before resize, latest_frame and the buffer: nothing sees the outside.
            frame = _masked_or_none(self.mask, frame, self._mask_state)
            if frame is None:
                continue

            if store_size is not None:
                frame = cv2.resize(frame, store_size, interpolation=cv2.INTER_AREA)

            self.latest_frame = frame

            ok, encoded = cv2.imencode(".jpg", frame, self._jpeg_params)
            if not ok:
                continue
            jpeg_bytes = encoded.tobytes()

            cutoff = now - self.keep_seconds
            with self.buf_lock:
                self.buf.append((now, jpeg_bytes))
                while self.buf and self.buf[0][0] < cutoff:
                    self.buf.popleft()

    # â”€â”€ public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def get_latest(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.latest_frame is None:
            return False, None
        return True, self.latest_frame

    def get_clip_last_seconds(
        self, clip_seconds: float,
    ) -> Tuple[List[np.ndarray], float, float, float]:
        """Decompress JPEG buffer and return frames for the last N seconds."""
        now = time.time()
        cutoff = now - float(clip_seconds)
        with self.buf_lock:
            items = [(t, b) for (t, b) in self.buf if t >= cutoff]
        if len(items) < 2:
            return [], now, now, float(self.cfg.STORE_FPS)
        frames = []
        for _, jpeg_bytes in items:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
        if len(frames) < 2:
            return [], now, now, float(self.cfg.STORE_FPS)
        return (
            frames,
            items[0][0],
            items[-1][0],
            float(self.cfg.STORE_FPS),
        )

    def get_frames_between(self, t0: float, t1: float) -> List[Tuple[float, np.ndarray]]:
        """Decompress the buffered frames taken in ``[t0, t1]``, each with its own time (the box's owner video
        reaches past the clip window, 2026-10-22). [] when none are buffered."""
        with self.buf_lock:
            items = [(t, b) for (t, b) in self.buf if t0 <= t <= t1]
        out = []
        for ts, jpeg_bytes in items:
            frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                out.append((ts, frame))
        return out

    def is_opened(self) -> bool:
        with self.lock:
            return self.capture is not None and self.capture.isOpened()

    def release(self) -> None:
        self.running = False
        try:
            self.thread.join(timeout=2)
        except Exception:
            pass
        with self.lock:
            if self.capture is not None:
                try:
                    self.capture.release()
                except Exception:
                    pass
                self.capture = None


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Threaded RTSP capture â€” main-stream (JPEG-compressed buffer for VLM crops)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

CHIP_TRIES = 2        # a chip that never gave a frame is left after this many opens with none


def _open_main(src: str, cfg: Config, software: bool = False) -> "cv2.VideoCapture":
    """The main stream, decoded on the graphics chip when there is one (OpenCV falls back to software by itself),
    with the open/read timeouts given AT open, where FFmpeg honours them.

    2026-10-11: five 2592x1520 main streams decoded in software held the N150 at 100% CPU; the starved readers
    lost data and the Eye's crops carried smeared ghosts of the person ("a man kicks a person lying on the
    ground" - one man walking past a trailer). *software*: the processor decodes, for a stream the chip opens but
    gives no frame of (MainStreamThread._no_frame)."""
    params = []
    accel = "VIDEO_ACCELERATION_NONE" if software else "VIDEO_ACCELERATION_ANY"
    for name, value in (("CAP_PROP_HW_ACCELERATION", getattr(cv2, accel, None)),
                        ("CAP_PROP_OPEN_TIMEOUT_MSEC", int(cfg.OPEN_TIMEOUT_MSEC)),
                        ("CAP_PROP_READ_TIMEOUT_MSEC", int(cfg.READ_TIMEOUT_MSEC))):
        prop = getattr(cv2, name, None)
        if prop is not None and value is not None:
            params += [prop, value]
    try:
        return cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)
    except Exception:  # noqa: BLE001 - an OpenCV without open parameters: as before
        return cv2.VideoCapture(src, cv2.CAP_FFMPEG)


class MainStreamThread:
    """
    Read main-stream RTSP continuously, store JPEG-compressed frames in a
    rolling buffer.  Decompression only happens at save time, keeping memory
    usage ~30-60x lower than raw numpy buffers for high-res streams.
    """

    def __init__(self, cfg: Config, src: str, mask: Optional[ZoneMask] = None, name: str = ""):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", cfg.OPENCV_FFMPEG_CAPTURE_OPTIONS)
        self.cfg = cfg
        self.src = src
        self.mask = mask or ZoneMask(None)   # blacks out everything outside the camera's watch zone
        self._mask_state = _MaskFailState(f"{name} main-stream".strip())  # name only: src holds the password
        self.capture: Optional[cv2.VideoCapture] = None
        self.lock = threading.Lock()
        self.buf: deque[Tuple[float, bytes]] = deque()
        self.buf_lock = threading.Lock()
        self.running = True
        self.last_frame_ts = 0.0
        self.reconnect_backoff = float(cfg.RECONNECT_BACKOFF_START)
        self.store_interval = 1.0 / max(1e-6, float(cfg.MAIN_STORE_FPS))
        self.last_store_ts = 0.0
        self.keep_seconds = float(cfg.CLIP_SECONDS) + float(cfg.POST_ROLL_SEC) + 2.0
        self._jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.MAIN_JPEG_QUALITY)]
        self._frame_shape: Optional[Tuple[int, int]] = None
        self.name = name
        self._software = False       # decoding on the processor: the chip gave no frame of this stream
        self._chip_works = False     # the chip gave a frame once: a silence is the camera's, never the chip's
        self._empty_opens = 0        # opens in a row, on the chip, with no frame
        self._got_frame = False      # since the last open
        # The camera is opened on the reader's own thread: one that does not answer (a recorder still booting after
        # a power cut) must not hold up the box's start; the owner's assistant starts after the readers (2026-10-11).
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    # â”€â”€ internal â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _open_capture(self) -> None:
        with self.lock:
            if self.capture is not None:
                try:
                    self.capture.release()
                except Exception:
                    pass
            cap = _open_main(self.src, self.cfg, self._software)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            self.capture = cap
            self._got_frame = False
            self.last_frame_ts = time.time()

    def _may_use_software(self) -> bool:
        """config.yaml ``main_stream.software_cameras`` names this camera ("ch8" is ``<site>_ch8``), or all."""
        return any(n == "all" or self.name == n or self.name.endswith("_" + n) for n in self.cfg.MAIN_SOFTWARE_CAMERAS)

    def _no_frame(self) -> None:
        """The stream opened and gave no frame: choose the decoder for the next open.

        2026-12-04: the Intel chip opened the 1920x1080 main streams of cameras 2, 5 and 8 and gave nothing, so the
        Eye only had the small sub stream there. Software costs about a quarter of a core per such stream, so a
        camera whose chip ever worked stays on the chip, and when software gives nothing either the chip is tried
        again (the camera or the recorder is the one that is silent)."""
        if self._got_frame or self._chip_works or not self._may_use_software():
            return
        if self._software:
            self._software, self._empty_opens = False, 0
            return
        self._empty_opens += 1
        if self._empty_opens >= CHIP_TRIES:
            self._software = True
            log.warning("[%s] the graphics chip gives no frame of the main stream; trying software", self.name)

    def _reconnect(self) -> None:
        time.sleep(self.reconnect_backoff)
        self.reconnect_backoff = min(
            self.reconnect_backoff * 1.5,
            float(self.cfg.RECONNECT_BACKOFF_MAX),
        )
        self._open_capture()

    def _reader(self) -> None:
        self._open_capture()
        while self.running:
            with self.lock:
                cap = self.capture
            if cap is None or not cap.isOpened():
                self._reconnect()
                continue

            # Every frame is decoded (grab), only the stored ones (store_fps of ~20) are converted to pictures
            # (retrieve): 61% -> 42% of a core per 2592x1520 stream, 20% with the Intel chip decoding (11.10).
            ret = cap.grab()
            now = time.time()

            if not ret:
                if now - self.last_frame_ts > float(self.cfg.FREEZE_RECONNECT_AFTER_SEC):
                    self._no_frame()
                    self._reconnect()
                else:
                    time.sleep(0.01)
                continue

            self.last_frame_ts = now
            self._got_frame = True
            self._chip_works = self._chip_works or not self._software
            self.reconnect_backoff = float(self.cfg.RECONNECT_BACKOFF_START)

            if (now - self.last_store_ts) < self.store_interval:
                continue
            ret, frame = cap.retrieve()
            if not ret or frame is None:
                continue
            self.last_store_ts = now
            frame = _masked_or_none(self.mask, frame, self._mask_state)
            if frame is None:
                continue

            self._frame_shape = (frame.shape[0], frame.shape[1])
            ok, encoded = cv2.imencode(".jpg", frame, self._jpeg_params)
            if not ok:
                continue
            jpeg_bytes = encoded.tobytes()

            cutoff = now - self.keep_seconds
            with self.buf_lock:
                self.buf.append((now, jpeg_bytes))
                while self.buf and self.buf[0][0] < cutoff:
                    self.buf.popleft()

    # â”€â”€ public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @property
    def frame_shape(self) -> Optional[Tuple[int, int]]:
        """(height, width) of the native main-stream frames, or None."""
        return self._frame_shape

    def get_clip_frames(
        self, clip_seconds: float,
    ) -> Tuple[List[np.ndarray], float, float, float]:
        """Decompress JPEG buffer and return frames for the last N seconds."""
        now = time.time()
        cutoff = now - float(clip_seconds)
        with self.buf_lock:
            items = [(t, b) for (t, b) in self.buf if t >= cutoff]
        if len(items) < 2:
            return [], now, now, float(self.cfg.MAIN_STORE_FPS)
        frames = []
        for _, jpeg_bytes in items:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
        if len(frames) < 2:
            return [], now, now, float(self.cfg.MAIN_STORE_FPS)
        return (
            frames,
            items[0][0],
            items[-1][0],
            float(self.cfg.MAIN_STORE_FPS),
        )

    def buffer_duration(self) -> float:
        """Return the time span (seconds) currently held in the buffer."""
        with self.buf_lock:
            if len(self.buf) < 2:
                return 0.0
            return self.buf[-1][0] - self.buf[0][0]

    def is_opened(self) -> bool:
        with self.lock:
            return self.capture is not None and self.capture.isOpened()

    def release(self) -> None:
        self.running = False
        try:
            self.thread.join(timeout=2)
        except Exception:
            pass
        with self.lock:
            if self.capture is not None:
                try:
                    self.capture.release()
                except Exception:
                    pass
                self.capture = None

