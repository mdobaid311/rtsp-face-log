"""Face log - command line.

    python main.py run                 watch the camera and log entries (default)
    python main.py enroll              re-read photos in known_faces/ and report
    python main.py unknowns            list unknown visitors saved so far
    python main.py name unknown-0003 "Ali"
                                          turn an unknown visitor into a known person
    python main.py check               test the models and the camera connection

Add --config path\\to\\config.toml to use another config file.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(args):
    from facelog.config import load_config
    return load_config(args.config)


def _engine(cfg):
    from facelog.engine import OpenCVFaceEngine
    r = cfg.recognition
    return OpenCVFaceEngine(cfg.paths.models, r.detection_score, r.min_face_size, r.detection_width)


def cmd_run(args) -> int:
    from facelog.app import Watcher, describe_source
    from facelog.camera import FrameSource
    from facelog.gallery import Gallery
    from facelog.recorder import Recorder

    cfg = _load(args)
    if args.source:
        cfg.camera.source = args.source
    engine = _engine(cfg)
    gallery = Gallery(cfg.paths.known_faces, cfg.paths.data, cfg.recognition.match_threshold)
    gallery.load(engine)
    recorder = Recorder(cfg.paths.data, cfg.camera.name, cfg.logging.cooldown_seconds,
                        cfg.logging.save_full_frame, cfg.logging.max_snapshots_per_unknown)
    print(f"[camera] Source: {describe_source(cfg)}")
    print(f"[log] Writing entries to {recorder.log_path}")
    print("Press Ctrl+C here (or Q in the video window) to stop.")
    source = FrameSource(cfg.camera.source, cfg.camera.rtsp_transport,
                         cfg.camera.reconnect_delay_seconds).start()
    show = cfg.display.show_window and not args.no_window
    entries = Watcher(cfg, engine, gallery, recorder).run(source, show)
    print(f"Logged {len(entries)} entr{'y' if len(entries) == 1 else 'ies'} this session.")
    return 0


def cmd_enroll(args) -> int:
    from facelog.gallery import Gallery
    cfg = _load(args)
    gallery = Gallery(cfg.paths.known_faces, cfg.paths.data, cfg.recognition.match_threshold)
    gallery.load(_engine(cfg))
    for name, embs in sorted(gallery.known.items()):
        print(f"  {name}: {len(embs)} photo(s)")
    if not gallery.known:
        print(f"No people yet. Make a folder per person in {cfg.paths.known_faces} "
              "and put a few clear face photos in it.")
    return 0


def cmd_unknowns(args) -> int:
    cfg = _load(args)
    udir = cfg.paths.data / "unknown"
    log = cfg.paths.data / "entries.csv"
    visits: dict[str, list[str]] = {}
    if log.exists():
        with open(log, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                if row.get("person_id", "").startswith("unknown-"):
                    visits.setdefault(row["person_id"], []).append(row["timestamp"])
    dirs = sorted(d for d in udir.iterdir() if d.is_dir()) if udir.exists() else []
    if not dirs:
        print("No unknown visitors saved yet.")
        return 0
    for d in dirs:
        seen = visits.get(d.name, [])
        photos = len(list(d.glob("*.jpg")))
        last = seen[-1] if seen else "-"
        print(f"  {d.name}: {len(seen)} visit(s), last {last}, {photos} photo(s) in {d}")
    print('\nTo name one: python main.py name unknown-0001 "Their Name"')
    return 0


def cmd_name(args) -> int:
    from facelog.gallery import Gallery, safe_name
    from facelog.recorder import rename_in_log
    cfg = _load(args)
    name = safe_name(args.name)
    gallery = Gallery(cfg.paths.known_faces, cfg.paths.data, cfg.recognition.match_threshold)
    dest, moved = gallery.promote_unknown(args.unknown_id, name)
    changed = rename_in_log(cfg.paths.data / "entries.csv", args.unknown_id, name)
    print(f"Moved {moved} photo(s) to {dest}.")
    print(f"Updated {changed} past log entr{'y' if changed == 1 else 'ies'} to '{name}'.")
    print("A running app picks this up within about 10 seconds; no restart needed.")
    return 0


def cmd_check(args) -> int:
    from facelog.camera import FrameSource
    from facelog.config import redact
    cfg = _load(args)
    if args.source:
        cfg.camera.source = args.source
    engine = _engine(cfg)
    print("Models loaded OK.")
    print(f"Connecting to {redact(cfg.camera.source)} ...")
    src = FrameSource(cfg.camera.source, cfg.camera.rtsp_transport, 2).start()
    frame = None
    deadline = time.time() + 15
    while frame is None and time.time() < deadline:
        frame = src.read(timeout=1)
    src.stop()
    if frame is None:
        print("No picture from the camera. Check the RTSP address, user name, password, "
              "and that this PC can reach the camera (try the same URL in VLC).")
        return 1
    h, w = frame.shape[:2]
    faces = engine.analyze(frame)
    print(f"Got a {w}x{h} frame from the camera; found {len(faces)} face(s) in it.")
    from facelog.gallery import write_image
    out = cfg.paths.data / "check_frame.jpg"
    write_image(out, frame)
    print(f"Saved that frame to {out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Recognise faces on an RTSP camera and log entries.")
    p.add_argument("--config", default=str(HERE / "config.toml"), help="path to config.toml")
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("run", help="watch the camera and log entries")
    r.add_argument("--source", help="override the camera: RTSP URL, webcam number or video file")
    r.add_argument("--no-window", action="store_true", help="don't show the video window")
    sub.add_parser("enroll", help="read photos in known_faces/ and report who is enrolled")
    sub.add_parser("unknowns", help="list unknown visitors")
    n = sub.add_parser("name", help="name an unknown visitor")
    n.add_argument("unknown_id", help="e.g. unknown-0003")
    n.add_argument("name", help="the person's name")
    c = sub.add_parser("check", help="test models and camera connection")
    c.add_argument("--source", help="override the camera source")

    args = p.parse_args(argv)
    if args.command is None:
        args = p.parse_args(["--config", args.config, "run"])
    handlers = {"run": cmd_run, "enroll": cmd_enroll, "unknowns": cmd_unknowns,
                "name": cmd_name, "check": cmd_check}
    try:
        return handlers[args.command](args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
