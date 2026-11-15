"""Step 2.1 – YOLO sometimes boxes one person twice (full body + upper body). Grey = discarded, green = kept."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv.step import VideoStep  # noqa: E402
from rcv.detection import DuplicateFilter, PersonDetector  # noqa: E402
from rcv.render import Color  # noqa: E402


class RemoveDuplicates(VideoStep):
    title = "2.1 Remove Duplicates"

    def __init__(self):
        super().__init__()
        self.detector = PersonDetector(self.config.model, self.config.conf)
        self.duplicate_filter = DuplicateFilter(self.config.dedupe_iou, self.config.dedupe_contain)

    def process(self, frame, now):
        detected = self.detector.detect(frame)
        kept = self.duplicate_filter.remove_duplicates(detected)

        for person in detected:
            if person not in kept:
                self.renderer.box(frame, person.box, Color.GREY, "doppelt")
        for person in kept:
            self.renderer.box(frame, person.box, Color.GREEN)

        self.renderer.panel(frame, [f"Roh: {len(detected)}", f"Ohne Duplikate: {len(kept)}"])
        return frame


if __name__ == "__main__":
    RemoveDuplicates().run()
