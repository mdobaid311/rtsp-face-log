"""End-to-end test of the app without a real camera or the neural models.

A fake face engine stands in for YuNet/SFace: it finds coloured squares in
the frame and gives each colour its own "face embedding". Everything else
(video reading, enrolment, matching, cooldown, confirmation, unknown ids,
snapshots, the CSV log and naming an unknown) is the real code.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facelog.app import Watcher  # noqa: E402
from facelog.camera import FrameSource  # noqa: E402
from facelog.config import load_config, redact  # noqa: E402
from facelog.engine import Face, crop_with_margin  # noqa: E402
from facelog.gallery import Gallery, write_image  # noqa: E402
from facelog.recorder import Recorder, rename_in_log  # noqa: E402
import main as cli  # noqa: E402

COLORS = {"red": (0, 0, 255), "blue": (255, 0, 0), "green": (0, 255, 0)}
DIM = 128


def color_embedding(name: str) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    v = rng.normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeEngine:
    """Finds solid coloured squares and treats each colour as one person."""

    def analyze(self, frame):
        faces = []
        for name, bgr in COLORS.items():
            mask = cv2.inRange(frame, np.array(bgr) - 40, np.array(bgr) + 40)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < 60 * 60:
                    continue
                box = (int(x), int(y), int(w), int(h))
                faces.append(Face(box, 0.99, color_embedding(name), crop_with_margin(frame, box)))
        return faces

    def embed_photo(self, image):
        faces = self.analyze(image)
        return faces[0].embedding if faces else None


def frame_with(color: str | None, w=640, h=480):
    f = np.full((h, w, 3), 90, np.uint8)
    if color:
        cv2.rectangle(f, (250, 150), (370, 270), COLORS[color], -1)
    return f


def write_video(path: Path, timeline, fps=10):
    """timeline: list of (seconds, colour or None)."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480))
    assert vw.isOpened(), "VideoWriter failed"
    for seconds, color in timeline:
        for _ in range(int(seconds * fps)):
            vw.write(frame_with(color))
    vw.release()


def read_log(path: Path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="facelog-test-"))
        (self.dir / "known_faces" / "Alice").mkdir(parents=True)
        write_image(self.dir / "known_faces" / "Alice" / "1.png", frame_with("red"))
        # Alice (red) 0-3s, empty, stranger (blue) 5-8s, empty, one stray
        # green frame, Alice again at 15s (after the 5 s cooldown), stranger again.
        self.video = self.dir / "door.avi"
        write_video(self.video, [
            (3, "red"), (2, None), (3, "blue"), (3, None),
            (0.1, "green"), (3.9, None), (2, "red"), (6, None), (2, "blue"),
        ])
        (self.dir / "config.toml").write_text(f"""
[camera]
source = "{self.video.as_posix()}"
name = "test-door"
process_every_n_frames = 1
[recognition]
confirm_frames = 2
[logging]
cooldown_seconds = 5
[display]
show_window = false
""", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _run(self):
        cfg = load_config(self.dir / "config.toml")
        engine = FakeEngine()
        gallery = Gallery(cfg.paths.known_faces, cfg.paths.data, cfg.recognition.match_threshold)
        gallery.load(engine, verbose=False)
        recorder = Recorder(cfg.paths.data, cfg.camera.name, cfg.logging.cooldown_seconds)
        src = FrameSource(cfg.camera.source).start()
        Watcher(cfg, engine, gallery, recorder).run(src, show_window=False)
        return cfg

    def test_full_run(self):
        cfg = self._run()
        rows = read_log(cfg.paths.data / "entries.csv")
        got = [(r["name"], r["person_id"]) for r in rows]
        self.assertEqual(got, [
            ("Alice", "Alice"),
            ("Unknown", "unknown-0001"),
            ("Alice", "Alice"),
            ("Unknown", "unknown-0001"),  # same stranger keeps the same id
        ])
        # The single stray green frame was not confirmed, so no unknown-0002.
        self.assertFalse((cfg.paths.data / "unknown" / "unknown-0002").exists())
        for r in rows:
            self.assertEqual(r["camera"], "test-door")
            self.assertTrue((cfg.paths.data / r["face_snapshot"]).exists())
            self.assertTrue((cfg.paths.data / r["frame_snapshot"]).exists())
        self.assertTrue(list((cfg.paths.data / "unknown" / "unknown-0001").glob("*.jpg")))

        # Name the stranger, then run the same video again from a clean log.
        rc = cli.main(["--config", str(self.dir / "config.toml"), "name", "unknown-0001", "Bob"])
        self.assertEqual(rc, 0)
        rows = read_log(cfg.paths.data / "entries.csv")
        self.assertEqual([r["name"] for r in rows], ["Alice", "Bob", "Alice", "Bob"])
        self.assertEqual(rows[1]["person_id"], "unknown-0001")
        self.assertTrue(list((self.dir / "known_faces" / "Bob").glob("*.jpg")))
        self.assertFalse((cfg.paths.data / "unknown" / "unknown-0001").exists())

        (cfg.paths.data / "entries.csv").unlink()
        cfg = self._run()
        rows = read_log(cfg.paths.data / "entries.csv")
        self.assertEqual([r["name"] for r in rows], ["Alice", "Bob", "Alice", "Bob"])

    def test_restart_does_not_relog(self):
        cfg = load_config(self.dir / "config.toml")
        rec = Recorder(cfg.paths.data, "x", cooldown=300)
        face = FakeEngine().analyze(frame_with("red"))[0]
        import time
        now = time.time()
        rec.log_entry(now, "Alice", "Alice", 0.9, face, frame_with("red"))
        rec2 = Recorder(cfg.paths.data, "x", cooldown=300)  # simulates a restart
        self.assertTrue(rec2.is_present("Alice", now + 10))
        self.assertFalse(rec2.is_present("Alice", now + 400))

    def test_config_and_redaction(self):
        os.environ["CAM_PASSWORD_TEST"] = "s3cret"
        (self.dir / "c2.toml").write_text(
            '[camera]\nsource = "rtsp://admin:${CAM_PASSWORD_TEST}@10.0.0.5:554/s1"\n',
            encoding="utf-8")
        cfg = load_config(self.dir / "c2.toml")
        self.assertEqual(cfg.camera.source, "rtsp://admin:s3cret@10.0.0.5:554/s1")
        self.assertEqual(redact(cfg.camera.source), "rtsp://admin:****@10.0.0.5:554/s1")
        self.assertEqual(cfg.paths.data, (self.dir / "data").resolve())
        os.environ["FACELOG_RTSP_URL"] = "rtsp://u:p@cam/live"
        try:
            self.assertEqual(load_config(self.dir / "c2.toml").camera.source, "rtsp://u:p@cam/live")
        finally:
            del os.environ["FACELOG_RTSP_URL"]

    def test_rename_in_log_missing_file(self):
        self.assertEqual(rename_in_log(self.dir / "nope.csv", "unknown-0001", "X"), 0)


if __name__ == "__main__":
    unittest.main()
