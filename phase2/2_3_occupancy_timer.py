"""Step 2.3 – occupied only after occupy_after_sec (walking past does not count),
free only after free_after_sec empty (being hidden for a moment does not count)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv.step import VideoStep  # noqa: E402
from rcv.detection import DuplicateFilter, PersonDetector  # noqa: E402
from rcv.tables import TableManager  # noqa: E402


class OccupancyTimer(VideoStep):
    title = "2.3 Occupancy Timer"

    def __init__(self):
        super().__init__()
        self.detector = PersonDetector(self.config.model, self.config.conf)
        self.duplicate_filter = DuplicateFilter(self.config.dedupe_iou, self.config.dedupe_contain)
        self.tables = TableManager.from_config(self.config)

    def process(self, frame, now):
        people = self.duplicate_filter.remove_duplicates(self.detector.detect(frame))
        self.tables.update(now, people, seated_only=False)

        self.renderer.tables(frame, self.tables, now, show_guests=False)
        self.renderer.people(frame, people)
        self.renderer.panel(frame, [f"Tische belegt: {self.tables.occupied_count}/{len(self.tables)}"])
        return frame


if __name__ == "__main__":
    OccupancyTimer().run()
