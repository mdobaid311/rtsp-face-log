"""Loads config.toml and fills in defaults."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    source: str = ""
    name: str = "camera"
    rtsp_transport: str = "tcp"
    process_every_n_frames: int = 3
    reconnect_delay_seconds: float = 5.0


@dataclass
class RecognitionConfig:
    match_threshold: float = 0.40
    detection_score: float = 0.80
    min_face_size: int = 60
    detection_width: int = 960
    confirm_frames: int = 2


@dataclass
class LoggingConfig:
    cooldown_seconds: float = 300.0
    save_full_frame: bool = True
    max_snapshots_per_unknown: int = 20


@dataclass
class PathsConfig:
    known_faces: Path = Path("known_faces")
    data: Path = Path("data")
    models: Path = Path("models")


@dataclass
class DisplayConfig:
    show_window: bool = True


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


def _fill(obj, values: dict, base_dir: Path) -> None:
    for key, value in values.items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown setting '{key}' in config")
        current = getattr(obj, key)
        if isinstance(current, Path):
            p = Path(value)
            value = p if p.is_absolute() else base_dir / p
        elif isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, float):
            value = float(value)
        elif isinstance(current, int):
            value = int(value)
        setattr(obj, key, value)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    cfg = Config()
    base_dir = path.parent
    # Relative folders are always resolved next to the config file.
    for name in ("known_faces", "data", "models"):
        setattr(cfg.paths, name, base_dir / getattr(cfg.paths, name))

    if path.exists():
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        for section, values in raw.items():
            if not hasattr(cfg, section):
                raise ValueError(f"Unknown section [{section}] in {path.name}")
            _fill(getattr(cfg, section), values, base_dir)
    else:
        raise FileNotFoundError(
            f"{path} not found. Copy config.example.toml to config.toml and edit it."
        )

    # The environment variable wins, so the password never has to live in a file.
    env_url = os.environ.get("FACELOG_RTSP_URL")
    if env_url:
        cfg.camera.source = env_url
    # Allow ${VAR} or %VAR% inside the source, e.g. rtsp://admin:${CAM_PASS}@...
    cfg.camera.source = os.path.expandvars(cfg.camera.source)
    return cfg


def redact(url: str) -> str:
    """Hide the password in an RTSP URL before printing it."""
    if "://" in url and "@" in url:
        scheme, rest = url.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:****@{host}"
    return url
