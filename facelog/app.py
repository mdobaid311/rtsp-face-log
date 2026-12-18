"""The watch loop: read frames, recognise faces, log entries."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import FrameSource
from .config import Config, redact
from .gallery import Gallery
from .recorder import Recorder

PENDING_GAP_SECONDS = 3.0      # sightings further apart than this don't count together
RELOAD_CHECK_SECONDS = 10.0    # how often to look for new photos in known_faces/


@dataclass
class _Pending:
    count: int
    last: float
    embedding: np.ndarray | None = None  # only for brand-new unknown faces


class Watcher:
    def __init__(self, cfg: Config, engine, gallery: Gallery, recorder: Recorder):
        self.cfg = cfg
        self.engine = engine
        self.gallery = gallery
        self.recorder = recorder
        self.pending: dict[str, _Pending] = {}
        self.pending_new: list[_Pending] = []
        self.entries: list[dict] = []

    # -- one frame --------------------------------------------------------
    def process(self, frame: np.ndarray, now: float):
        """Recognise faces in one frame. Returns [(face, label, logged_row_or_None)]."""
        results = []
        threshold = self.cfg.recognition.match_threshold
        for face in self.engine.analyze(frame):
            name, score = self.gallery.match_known(face.embedding)
            if name:
                pid, label = name, name
            else:
                uid, uscore = self.gallery.match_unknown(face.embedding)
                if uid:
                    pid, label, score = uid, "Unknown", uscore
                else:
                    pid, label = None, "Unknown"
            row = self._handle(face, pid, label, score, frame, now, threshold)
            shown = row["person_id"] if row else (pid or "new face")
            results.append((face, label if label != "Unknown" else f"Unknown ({shown})", row))
        self._expire(now)
        return results

    def _handle(self, face, pid, label, score, frame, now, threshold):
        need = max(1, self.cfg.recognition.confirm_frames)
        if pid is not None:
            if self.recorder.is_present(pid, now):
                self.recorder.touch(pid, now)
                if pid.startswith("unknown-"):
                    self.gallery.add_unknown_sample(pid, face.embedding)
                return None
            p = self.pending.get(pid)
            if p is None or now - p.last > PENDING_GAP_SECONDS:
                p = self.pending[pid] = _Pending(0, now)
            p.count += 1
            p.last = now
            if p.count < need:
                return None
            del self.pending[pid]
            return self._log(now, label, pid, score, face, frame)

        # A face that matches nobody yet: confirm it over a few frames first,
        # so a single blurry frame doesn't create a new "unknown" person.
        match = None
        for p in self.pending_new:
            if float(p.embedding @ face.embedding) >= threshold:
                match = p
                break
        if match is None:
            match = _Pending(0, now, face.embedding)
            self.pending_new.append(match)
        match.count += 1
        match.last = now
        if match.count < need:
            return None
        self.pending_new.remove(match)
        uid = self.gallery.create_unknown(face.embedding)
        return self._log(now, "Unknown", uid, -1.0, face, frame)

    def _log(self, now, name, pid, score, face, frame):
        row = self.recorder.log_entry(now, name, pid, score, face, frame)
        self.entries.append(row)
        print(f"[entry] {row['date']} {row['time']}  {name}"
              + (f" ({pid})" if pid != name else "")
              + (f"  similarity {row['similarity']}" if row["similarity"] else ""))
        return row

    def _expire(self, now):
        self.pending = {k: v for k, v in self.pending.items() if now - v.last <= PENDING_GAP_SECONDS}
        self.pending_new = [p for p in self.pending_new if now - p.last <= PENDING_GAP_SECONDS]

    # -- the loop ---------------------------------------------------------
    def run(self, source: FrameSource, show_window: bool, max_seconds: float | None = None):
        start = time.time()
        frame_no = 0
        last_reload = time.time()
        every = max(1, self.cfg.camera.process_every_n_frames)
        window = "Face log - press Q to quit"
        last_results = []
        try:
            while True:
                if max_seconds is not None and time.time() - start > max_seconds:
                    break
                frame = source.read()
                if frame is None:
                    if not source.live:
                        break  # end of video file
                    continue
                frame_no += 1
                now = source.clock(start)
                if frame_no % every == 0:
                    last_results = self.process(frame, now)
                if show_window:
                    show_window = self._show(window, frame, last_results)
                    if show_window is None:
                        break
                if time.time() - last_reload > RELOAD_CHECK_SECONDS:
                    last_reload = time.time()
                    if self.gallery.changed():
                        print("[faces] Face folders changed, reloading...")
                        self.gallery.load(self.engine)
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            source.stop()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        return self.entries

    @staticmethod
    def _show(window, frame, results):
        view = frame.copy()
        for face, label, _ in results:
            x, y, w, h = face.box
            color = (0, 200, 0) if not label.startswith("Unknown") else (0, 140, 255)
            cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
            cv2.putText(view, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2, cv2.LINE_AA)
        H, W = view.shape[:2]
        if W > 1280:
            view = cv2.resize(view, (1280, int(H * 1280 / W)))
        try:
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            print("[display] This OpenCV build can't open windows; running without one.")
            return False
        if key in (ord("q"), ord("Q"), 27):
            return None
        return True


def describe_source(cfg: Config) -> str:
    return redact(cfg.camera.source) if cfg.camera.source else "(not set)"
