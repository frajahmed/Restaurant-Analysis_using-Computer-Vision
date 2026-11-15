"""Step 1.2 – keep only the class "person" above a minimum confidence."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv.step import VideoStep  # noqa: E402
from rcv.detection import PersonDetector  # noqa: E402


class PeopleDetection(VideoStep):
    title = "1.2 People Detection"

    def __init__(self):
        super().__init__()
        self.detector = PersonDetector(self.config.model, self.config.conf)

    def process(self, frame, now):
        for person in self.detector.detect(frame):
            self.renderer.box(frame, person.box, text=f"Person {person.confidence:.2f}")
        return frame


if __name__ == "__main__":
    PeopleDetection().run()
