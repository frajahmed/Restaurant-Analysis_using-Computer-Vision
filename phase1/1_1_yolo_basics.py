"""Step 1.1 – run YOLO11 on the video and show all 80 COCO classes it finds.
Model sizes from fast to accurate: yolo11n, s, m, l, x. Usage: python main.py 1.1 [model.pt]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv.step import VideoStep  # noqa: E402


class YoloBasics(VideoStep):
    title = "1.1 YOLO Basics"

    def __init__(self, model_name: str | None = None):
        super().__init__()
        from ultralytics import YOLO
        self.model = YOLO(model_name or self.config.model)

    def process(self, frame, now):
        started = time.perf_counter()
        result = self.model(frame, verbose=False)[0]
        annotated = result.plot()
        fps = 1.0 / max(1e-6, time.perf_counter() - started)
        self.renderer.panel(annotated, [f"Objekte: {len(result.boxes)}", f"FPS: {fps:.1f}"])
        return annotated


if __name__ == "__main__":
    YoloBasics(sys.argv[1] if len(sys.argv) > 1 else None).run()
