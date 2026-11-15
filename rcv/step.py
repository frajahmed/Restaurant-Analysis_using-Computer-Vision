from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .config import Config
from .render import Renderer, Window
from .video import VideoSource


class VideoStep(ABC):
    """Shared read → process → show loop, so each learning step only implements its own ``process``."""

    title: str = "Restaurant CV"

    def __init__(self, config: Config | None = None):
        self.config = config or Config.load()
        VideoSource.ensure_exists(self.config.source)   # before a slow model download, not after
        self.renderer = Renderer()

    @abstractmethod
    def process(self, frame: np.ndarray, now: float) -> np.ndarray:
        ...

    def on_finish(self) -> None:
        pass

    def run(self) -> None:
        try:
            with VideoSource(self.config.source, self.config.process_width) as source, \
                    Window(self.title) as window:
                for frame in source:
                    if not window.show(self.process(frame, source.timestamp)):
                        break
        finally:
            self.on_finish()
