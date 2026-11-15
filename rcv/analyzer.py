from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config
from .detection import Detector, DuplicateFilter, Person, PersonDetector, PostureClassifier
from .tables import TableManager, Visit


@dataclass
class FrameResult:
    timestamp: float
    people: list[Person]
    detected_before_dedupe: list[Person] = field(default_factory=list)
    finished_visits: list[Visit] = field(default_factory=list)

    @property
    def standing_count(self) -> int:
        return sum(p.is_standing for p in self.people)


class RestaurantAnalyzer:
    """Detection → duplicate filter → posture → tables. ``detector`` is injectable so tests run without YOLO."""

    def __init__(self, config: Config, detector: Detector | None = None, use_pose: bool = True):
        self.config = config
        self.use_pose = use_pose
        self.detector: Detector = detector or PersonDetector(
            config.pose_model if use_pose else config.model, config.conf)
        self.duplicate_filter = DuplicateFilter(config.dedupe_iou, config.dedupe_contain)
        self.posture_classifier = PostureClassifier(config.sit_ratio)
        self.tables = TableManager.from_config(config)

    def process(self, frame: np.ndarray, timestamp: float) -> FrameResult:
        detected = self.detector.detect(frame)
        people = self.duplicate_filter.remove_duplicates(detected)
        if self.use_pose:
            self.posture_classifier.classify_all(people)
        finished_visits = self.tables.update(timestamp, people, seated_only=self.use_pose)
        return FrameResult(timestamp, people, detected, finished_visits)

    def summary(self, result: FrameResult) -> dict[str, Any]:
        seats = self.config.total_seats
        guests = self.tables.guests
        return {
            "people_total": len(result.people),
            "standing": result.standing_count,
            "guests": guests,
            "seats_total": seats,
            "capacity": round(guests / max(1, seats), 3),
            "tables_occupied": self.tables.occupied_count,
            "tables_total": len(self.tables),
            "tables": [t.to_dict(result.timestamp) for t in self.tables],
        }
