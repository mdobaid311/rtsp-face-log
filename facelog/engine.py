"""Face detection (YuNet) and recognition (SFace), both built into OpenCV.

No dlib, no CMake, no Visual Studio build tools: `pip install opencv-python`
is all it needs on Windows. The two small ONNX model files are fetched once
by download_models.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in full-frame pixels
    score: float                    # detection confidence
    embedding: np.ndarray           # unit-length feature vector
    crop: np.ndarray                # face image with a little margin, for snapshots


def crop_with_margin(frame: np.ndarray, box, margin: float = 0.35) -> np.ndarray:
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return frame[y0:y1, x0:x1].copy()


class OpenCVFaceEngine:
    def __init__(self, models_dir: Path, detection_score: float = 0.8,
                 min_face_size: int = 60, detection_width: int = 960):
        det_path = Path(models_dir) / DETECTOR_FILE
        rec_path = Path(models_dir) / RECOGNIZER_FILE
        missing = [p.name for p in (det_path, rec_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model file(s) in {models_dir}: {', '.join(missing)}. "
                "Run: python download_models.py"
            )
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("Your OpenCV is too old. Run: pip install -U opencv-python")
        self.detection_width = detection_width
        self.min_face_size = min_face_size
        self.detector = cv2.FaceDetectorYN.create(
            str(det_path), "", (320, 320), detection_score, 0.3, 5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")

    def _detect(self, frame: np.ndarray) -> np.ndarray:
        H, W = frame.shape[:2]
        scale = 1.0
        small = frame
        if self.detection_width and W > self.detection_width:
            scale = self.detection_width / W
            small = cv2.resize(frame, (int(W * scale), int(H * scale)))
        h, w = small.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(small)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        faces = faces.copy()
        faces[:, :14] /= scale  # back to full-resolution coordinates
        return faces

    def _embed(self, frame: np.ndarray, row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, row)
        feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)

    def analyze(self, frame: np.ndarray) -> list[Face]:
        out: list[Face] = []
        for row in self._detect(frame):
            x, y, w, h = (int(v) for v in row[:4])
            if min(w, h) < self.min_face_size:
                continue
            emb = self._embed(frame, row)
            box = (x, y, w, h)
            out.append(Face(box, float(row[14]), emb, crop_with_margin(frame, box)))
        return out

    def embed_photo(self, image: np.ndarray) -> np.ndarray | None:
        """Embedding of the largest face in an enrolment photo (any size face)."""
        rows = self._detect(image)
        if len(rows) == 0:
            # Tight face crops sometimes fail; add a border and try once more.
            h, w = image.shape[:2]
            pad = max(h, w) // 2
            image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            rows = self._detect(image)
        if len(rows) == 0:
            return None
        row = max(rows, key=lambda r: r[2] * r[3])
        return self._embed(image, row)
