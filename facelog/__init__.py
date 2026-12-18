"""Face log: watch an RTSP camera, recognise faces, log who came in and when."""
import os as _os

# Keep OpenCV/FFmpeg from flooding the console while the camera reconnects.
_os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
_os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

__version__ = "1.0.0"
