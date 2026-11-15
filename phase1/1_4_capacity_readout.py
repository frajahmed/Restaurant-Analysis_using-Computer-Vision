"""Step 1.4 – people compared with the number of seats (green < 60 %, yellow < 90 %, red above)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv.step import VideoStep  # noqa: E402
from rcv.detection import PersonDetector  # noqa: E402


class CapacityReadout(VideoStep):
    title = "1.4 Capacity Readout"

    def __init__(self):
        super().__init__()
        self.detector = PersonDetector(self.config.model, self.config.conf)
        self.seats = self.config.total_seats

    def process(self, frame, now):
        people = self.detector.detect(frame)
        for person in people:
            self.renderer.box(frame, person.box)

        occupancy = len(people) / max(1, self.seats)
        panel_bottom = self.renderer.panel(frame, [f"Gaeste: {len(people)} / {self.seats}",
                                                   f"Auslastung: {occupancy:.0%}"])
        self.renderer.progress_bar(frame, occupancy, (12, panel_bottom + 8))
        return frame


if __name__ == "__main__":
    CapacityReadout().run()
