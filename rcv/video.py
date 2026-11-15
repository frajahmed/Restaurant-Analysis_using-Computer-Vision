from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .config import ROOT

NETWORK_PREFIXES = ("rtsp", "http")


class VideoSource:
    """Video file, webcam index ("0") or RTSP/HTTP stream; frames are resized to ``width`` so table
    coordinates stay valid whatever the camera resolution."""

    def __init__(self, source: str, width: int | None = 1280, loop: bool = True):
        self.width = width
        self.loop = loop
        # Not reset when a file loops, so `timestamp` keeps increasing and timers never jump backwards.
        self.frames_read = 0

        self._source = source
        self._target = self._resolve(source)
        self.is_file = isinstance(self._target, str) and not self._target.startswith(NETWORK_PREFIXES)
        self._capture = self._open()
        self.fps: float = self._capture.get(cv2.CAP_PROP_FPS) or 25.0

    @classmethod
    def ensure_exists(cls, source: str) -> None:
        cls._resolve(source)

    @staticmethod
    def _resolve(source: str) -> int | str:
        source = str(source).strip()
        is_webcam_index = source.isdigit()
        if is_webcam_index:
            return int(source)
        if source.startswith(NETWORK_PREFIXES):
            return source
        path = Path(source)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(
                f"Video nicht gefunden: {path}\n"
                "-> Ein Restaurant-Video als videos/restaurant.mp4 speichern\n"
                "  oder mit 'python main.py testvideo' ein Testvideo erzeugen.")
        return str(path)

    def _open(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self._target)
        if not capture.isOpened():
            raise RuntimeError(f"Videoquelle kann nicht geöffnet werden: {self._source}")
        return capture

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if not self.width or frame.shape[1] == self.width:
            return frame
        height = int(frame.shape[0] * self.width / frame.shape[1])
        return cv2.resize(frame, (self.width, height))

    def read(self) -> np.ndarray | None:
        ok, frame = self._capture.read()
        if not ok and self.is_file and self.loop:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
        if not ok:
            return None
        self.frames_read += 1
        return self._resize(frame)

    @property
    def timestamp(self) -> float:
        # Video time for files keeps timers correct even when processing is slower than real time.
        return self.frames_read / self.fps if self.is_file else time.time()

    def reconnect(self) -> bool:
        self._capture.release()
        try:
            self._capture = self._open()
            return True
        except RuntimeError:
            return False

    def release(self) -> None:
        self._capture.release()

    def __iter__(self) -> Iterator[np.ndarray]:
        while (frame := self.read()) is not None:
            yield frame

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()
