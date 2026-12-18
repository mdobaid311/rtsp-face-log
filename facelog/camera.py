"""Reads frames from an RTSP camera, a webcam or a video file.

For live sources (RTSP, webcam) a background thread keeps only the newest
frame, so recognition never falls behind the camera and the stream buffer
never fills up. If the stream drops, it reconnects on its own.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2

from .config import redact

try:  # hide OpenCV's own warnings while the camera reconnects
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


def _parse_source(source: str):
    s = source.strip()
    if s.isdigit():
        return int(s), True  # webcam index
    if "://" in s:
        return s, True  # rtsp://, http://, etc.
    return s, False  # a video file: read every frame, no reconnect


class FrameSource:
    def __init__(self, source: str, rtsp_transport: str = "tcp", reconnect_delay: float = 5.0):
        if not source:
            raise ValueError(
                "No camera source set. Put your RTSP address in config.toml or "
                "set the FACELOG_RTSP_URL environment variable."
            )
        self.raw_source = source
        self.source, self.live = _parse_source(source)
        if not self.live and not Path(self.source).exists():
            raise FileNotFoundError(f"Video file not found: {self.source}")
        self.reconnect_delay = reconnect_delay
        if isinstance(self.source, str) and self.source.lower().startswith("rtsp"):
            # TCP is much more reliable than UDP for most home cameras and NVRs.
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS", f"rtsp_transport;{rtsp_transport}"
            )
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._last_read_id = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False

    # -- connection -------------------------------------------------------
    def _open(self) -> bool:
        if isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            return False
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        self._cap = cap
        return True

    def start(self) -> "FrameSource":
        if not self._open():
            if not self.live:
                raise RuntimeError(f"Could not open video file {self.source}")
            print(f"[camera] Could not connect to {redact(self.raw_source)}; will keep retrying.")
        else:
            self.connected = True
            print(f"[camera] Connected to {redact(str(self.raw_source))}")
        if self.live:
            self._thread = threading.Thread(target=self._reader, name="camera-reader", daemon=True)
            self._thread.start()
        return self

    def _reader(self) -> None:
        failures = 0
        while not self._stop.is_set():
            if self._cap is None:
                time.sleep(self.reconnect_delay)
                if self._open():
                    self.connected = True
                    failures = 0
                    print("[camera] Reconnected.")
                continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 25:
                    print("[camera] Stream lost. Reconnecting...")
                    self.connected = False
                    self._cap.release()
                    self._cap = None
                else:
                    time.sleep(0.04)
                continue
            failures = 0
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    # -- reading ----------------------------------------------------------
    def read(self, timeout: float = 2.0):
        """Return the next frame, or None (end of file / no new frame yet)."""
        if not self.live:
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            return frame if ok else None
        deadline = time.time() + timeout
        while time.time() < deadline and not self._stop.is_set():
            with self._lock:
                if self._frame_id != self._last_read_id and self._frame is not None:
                    self._last_read_id = self._frame_id
                    return self._frame.copy()
            time.sleep(0.01)
        return None

    def clock(self, start_time: float) -> float:
        """Time of the current frame: wall clock for live cameras, file time for videos."""
        if self.live or self._cap is None:
            return time.time()
        return start_time + self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
