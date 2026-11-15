from __future__ import annotations

import asyncio
import threading
from typing import AsyncIterator, Callable

import cv2
import numpy as np

# Motion-JPEG: browsers play this content type directly in an <img> tag, no player needed.
MJPEG_MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes | None:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes() if ok else None


class FrameBuffer:
    """Holds only the newest frame, so a slow browser never slows down the analysis thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None

    def put(self, jpeg: bytes | None) -> None:
        if jpeg is not None:
            with self._lock:
                self._jpeg = jpeg

    def get(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    async def mjpeg_stream(self, poll_interval_sec: float = 0.04) -> AsyncIterator[bytes]:
        last_sent: bytes | None = None
        while True:
            jpeg = self.get()
            if jpeg is not None and jpeg is not last_sent:
                last_sent = jpeg
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(poll_interval_sec)


class BackgroundWorker:
    """``target`` gets a stop event and must return soon after it is set."""

    def __init__(self, target: Callable[[threading.Event], None], name: str = "worker"):
        self._target = target
        self._name = name
        self._stop_requested = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self.stop()
        self._stop_requested.clear()
        self._thread = threading.Thread(target=self._target, args=(self._stop_requested,),
                                        name=self._name, daemon=True)
        self._thread.start()

    def stop(self, timeout_sec: float = 5.0) -> None:
        if self.is_running:
            self._stop_requested.set()
            self._thread.join(timeout=timeout_sec)
