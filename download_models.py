"""Download the two face models (about 40 MB in total) into models/.

Both come from the official OpenCV model zoo on GitHub:
  YuNet face detector     https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  SFace face recogniser   https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
MIN_BYTES = 100_000  # a Git LFS pointer file is ~130 bytes; the real models are far bigger


def fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 16):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done * 100 // total}%", end="", flush=True)
    print()
    if tmp.stat().st_size < MIN_BYTES:
        tmp.unlink()
        raise RuntimeError(f"{dest.name} downloaded but is too small; the link may have changed.")
    tmp.replace(dest)


def main() -> int:
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dest = models_dir / name
        if dest.exists() and dest.stat().st_size >= MIN_BYTES:
            print(f"  {name}: already there")
            continue
        print(f"  downloading {name} ...")
        try:
            fetch(url, dest)
        except Exception as e:  # noqa: BLE001
            print(f"  Failed: {e}\n  You can download it by hand from {url} into {models_dir}")
            return 1
    import cv2
    cv2.FaceDetectorYN.create(str(models_dir / "face_detection_yunet_2023mar.onnx"), "", (320, 320))
    cv2.FaceRecognizerSF.create(str(models_dir / "face_recognition_sface_2021dec.onnx"), "")
    print("Models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
