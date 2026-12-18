"""Known people (from known_faces/<Name>/ photos) and unknown visitors.

Known faces: put one or more clear photos of each person in
known_faces/<Name>/. Embeddings are cached in data/known_cache.json so
start-up stays fast; the cache refreshes when photos change.

Unknown faces: each new face that matches nobody gets an id such as
unknown-0003 and a folder data/unknown/unknown-0003/ holding its face
crops and an embeddings file, so the same stranger keeps the same id on
later visits. `python main.py name unknown-0003 "Ali"` turns them into
a known person.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
UNKNOWN_RE = re.compile(r"^unknown-(\d{4,})$")
MAX_UNKNOWN_EMBEDDINGS = 10


def read_image(path: Path):
    # cv2.imread can't open paths with non-ASCII characters on Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: Path, image) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if ok:
        buf.tofile(str(path))
    return bool(ok)


def safe_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().strip(".")
    if not name:
        raise ValueError("That name is empty after removing characters Windows doesn't allow.")
    return name


def _best(embs: np.ndarray, query: np.ndarray) -> float:
    return float(np.max(embs @ query)) if len(embs) else -1.0


class Gallery:
    def __init__(self, known_dir: Path, data_dir: Path, threshold: float):
        self.known_dir = Path(known_dir)
        self.data_dir = Path(data_dir)
        self.unknown_dir = self.data_dir / "unknown"
        self.cache_path = self.data_dir / "known_cache.json"
        self.threshold = threshold
        self.known: dict[str, np.ndarray] = {}
        self.unknown: dict[str, np.ndarray] = {}
        self._signature = None

    # -- known people -----------------------------------------------------
    def _photo_files(self):
        if not self.known_dir.exists():
            return []
        files = []
        for person in sorted(p for p in self.known_dir.iterdir() if p.is_dir()):
            for f in sorted(person.iterdir()):
                if f.suffix.lower() in IMAGE_EXTS:
                    files.append(f)
        return files

    def signature(self):
        sig = [(str(f), f.stat().st_mtime_ns) for f in self._photo_files()]
        if self.unknown_dir.exists():
            sig += [(str(d), 0) for d in sorted(self.unknown_dir.iterdir()) if d.is_dir()]
        return tuple(sig)

    def changed(self) -> bool:
        return self.signature() != self._signature

    def load(self, engine, verbose: bool = True) -> None:
        cache = {}
        if self.cache_path.exists():
            try:
                cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cache = {}
        new_cache, known = {}, {}
        skipped = []
        for f in self._photo_files():
            key = f"{f.relative_to(self.known_dir).as_posix()}|{f.stat().st_mtime_ns}"
            emb = cache.get(key)
            if emb is None:
                img = read_image(f)
                vec = engine.embed_photo(img) if img is not None else None
                emb = vec.tolist() if vec is not None else []
            new_cache[key] = emb
            if not emb:
                skipped.append(f)
                continue
            known.setdefault(f.parent.name, []).append(emb)
        self.known = {n: np.asarray(v, dtype=np.float32) for n, v in known.items()}
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(new_cache), encoding="utf-8")
        self._load_unknown()
        self._signature = self.signature()
        if verbose:
            total = sum(len(v) for v in self.known.values())
            print(f"[faces] {len(self.known)} known people from {total} photos; "
                  f"{len(self.unknown)} saved unknown faces.")
            for f in skipped:
                print(f"[faces] No face found in {f}, skipped it.")

    def match_known(self, emb: np.ndarray):
        best_name, best_score = None, -1.0
        for name, embs in self.known.items():
            s = _best(embs, emb)
            if s > best_score:
                best_name, best_score = name, s
        if best_score >= self.threshold:
            return best_name, best_score
        return None, best_score

    # -- unknown visitors -------------------------------------------------
    def _load_unknown(self) -> None:
        self.unknown = {}
        if not self.unknown_dir.exists():
            return
        for d in sorted(self.unknown_dir.iterdir()):
            f = d / "embeddings.npy"
            if d.is_dir() and UNKNOWN_RE.match(d.name) and f.exists():
                self.unknown[d.name] = np.load(f)

    def match_unknown(self, emb: np.ndarray):
        best_id, best_score = None, -1.0
        for uid, embs in self.unknown.items():
            s = _best(embs, emb)
            if s > best_score:
                best_id, best_score = uid, s
        if best_score >= self.threshold:
            return best_id, best_score
        return None, best_score

    def _next_unknown_id(self) -> str:
        nums = [int(m.group(1)) for d in (self.unknown_dir.iterdir() if self.unknown_dir.exists() else [])
                if (m := UNKNOWN_RE.match(d.name))]
        nums += [int(UNKNOWN_RE.match(u).group(1)) for u in self.unknown]
        return f"unknown-{(max(nums) + 1) if nums else 1:04d}"

    def create_unknown(self, emb: np.ndarray) -> str:
        uid = self._next_unknown_id()
        self.unknown[uid] = emb[None, :].astype(np.float32)
        self._save_unknown(uid)
        return uid

    def add_unknown_sample(self, uid: str, emb: np.ndarray) -> None:
        embs = self.unknown.get(uid)
        if embs is None or len(embs) >= MAX_UNKNOWN_EMBEDDINGS:
            return
        if _best(embs, emb) > 0.85:
            return  # nearly identical to what we have; not worth keeping
        self.unknown[uid] = np.vstack([embs, emb[None, :]]).astype(np.float32)
        self._save_unknown(uid)

    def _save_unknown(self, uid: str) -> None:
        d = self.unknown_dir / uid
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self.unknown[uid])
        self._signature = self.signature()

    # -- naming an unknown visitor ----------------------------------------
    def promote_unknown(self, uid: str, name: str) -> tuple[Path, int]:
        """Move an unknown visitor's face crops into known_faces/<name>/."""
        src = self.unknown_dir / uid
        if not src.is_dir():
            raise FileNotFoundError(f"No saved unknown face called {uid} in {self.unknown_dir}")
        dest = self.known_dir / safe_name(name)
        dest.mkdir(parents=True, exist_ok=True)
        moved = 0
        for f in sorted(src.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                shutil.move(str(f), str(dest / f"{uid}_{f.name}"))
                moved += 1
        shutil.rmtree(src)
        self.unknown.pop(uid, None)
        return dest, moved
