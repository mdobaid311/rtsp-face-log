"""Writes the entry log (data/entries.csv) and face snapshots.

A person is logged when they appear after being out of view for at least
`cooldown_seconds`. Someone standing in front of the camera for twenty
minutes is logged once, not every frame.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2

from .gallery import write_image

FIELDS = ["timestamp", "date", "time", "name", "person_id", "similarity", "camera",
          "face_snapshot", "frame_snapshot"]


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text)


class Recorder:
    def __init__(self, data_dir: Path, camera_name: str, cooldown: float,
                 save_full_frame: bool = True, max_unknown_snapshots: int = 20):
        self.data_dir = Path(data_dir)
        self.log_path = self.data_dir / "entries.csv"
        self.snap_dir = self.data_dir / "snapshots"
        self.unknown_dir = self.data_dir / "unknown"
        self.camera_name = camera_name
        self.cooldown = cooldown
        self.save_full_frame = save_full_frame
        self.max_unknown_snapshots = max_unknown_snapshots
        self.last_seen: dict[str, float] = {}
        self._unwritten: list[dict] = []
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._restore_last_seen()

    def _restore_last_seen(self) -> None:
        """After a restart, don't re-log people who were logged moments ago."""
        if not self.log_path.exists():
            return
        try:
            with open(self.log_path, newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    try:
                        ts = datetime.fromisoformat(row["timestamp"]).timestamp()
                    except (KeyError, ValueError):
                        continue
                    self.last_seen[row.get("person_id", "")] = ts
        except OSError:
            pass

    def is_present(self, person_id: str, now: float) -> bool:
        last = self.last_seen.get(person_id)
        return last is not None and now - last < self.cooldown

    def touch(self, person_id: str, now: float) -> None:
        self.last_seen[person_id] = now

    def log_entry(self, now: float, name: str, person_id: str, similarity: float,
                  face, frame) -> dict:
        when = datetime.fromtimestamp(now)
        stamp = when.strftime("%Y%m%d_%H%M%S")
        day_dir = self.snap_dir / when.strftime("%Y-%m-%d")
        base = f"{stamp}_{_slug(person_id)}"
        face_path = day_dir / f"{base}_face.jpg"
        write_image(face_path, face.crop)
        frame_path = ""
        if self.save_full_frame:
            annotated = frame.copy()
            x, y, w, h = face.box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)
            fp = day_dir / f"{base}_frame.jpg"
            write_image(fp, annotated)
            frame_path = str(fp.relative_to(self.data_dir))
        if person_id.startswith("unknown-"):
            self.save_unknown_crop(person_id, now, face.crop)
        row = {
            "timestamp": when.isoformat(timespec="seconds"),
            "date": when.strftime("%Y-%m-%d"),
            "time": when.strftime("%H:%M:%S"),
            "name": name,
            "person_id": person_id,
            "similarity": f"{similarity:.3f}" if similarity >= 0 else "",
            "camera": self.camera_name,
            "face_snapshot": str(face_path.relative_to(self.data_dir)),
            "frame_snapshot": frame_path,
        }
        self._append(row)
        self.last_seen[person_id] = now
        return row

    def save_unknown_crop(self, person_id: str, now: float, crop) -> None:
        d = self.unknown_dir / person_id
        existing = list(d.glob("*.jpg")) if d.exists() else []
        if len(existing) >= self.max_unknown_snapshots:
            return
        stamp = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        write_image(d / f"{stamp}.jpg", crop)

    def _append(self, row: dict) -> None:
        self._unwritten.append(row)
        new_file = not self.log_path.exists()
        try:
            with open(self.log_path, "a", newline="", encoding="utf-8-sig") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerows(self._unwritten)
            self._unwritten.clear()
        except PermissionError:
            # Usually entries.csv is open in Excel, which locks it on Windows.
            print(f"[log] Can't write {self.log_path.name} (is it open in Excel?). "
                  f"Holding {len(self._unwritten)} entr(ies) until it's free.")


def rename_in_log(log_path: Path, person_id: str, name: str) -> int:
    """Set the name on past rows for person_id. The person_id column keeps the old id."""
    if not log_path.exists():
        return 0
    with open(log_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    changed = 0
    for row in rows:
        if row.get("person_id") == person_id:
            row["name"] = name
            changed += 1
    if changed:
        tmp = log_path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(log_path)
    return changed
