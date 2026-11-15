from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

import cv2
import numpy as np

# typing.Tuple instead of tuple[...]: this alias is evaluated at runtime (Python 3.8 support).
Point = Tuple[float, float]


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_xyxy(cls, values: Sequence[float]) -> "Box":
        x1, y1, x2, y2 = (float(v) for v in values[:4])
        return cls(x1, y1, x2, y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def height_to_width(self) -> float:
        return self.height / max(1.0, self.width)

    def as_int(self) -> tuple[int, int, int, int]:
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)

    def center_at_height(self, fraction_from_top: float) -> Point:
        return (self.x1 + self.x2) / 2, self.y1 + fraction_from_top * self.height

    def intersection_area(self, other: "Box") -> float:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return max(0.0, w) * max(0.0, h)

    def iou(self, other: "Box") -> float:
        intersection = self.intersection_area(other)
        union = self.area + other.area - intersection
        return intersection / union if union > 0 else 0.0

    def fraction_inside(self, other: "Box") -> float:
        return self.intersection_area(other) / self.area if self.area > 0 else 0.0


class Polygon:
    def __init__(self, points: Iterable[Sequence[float]]):
        self.points: list[list[int]] = [[int(x), int(y)] for x, y in points]
        if len(self.points) < 3:
            raise ValueError("Ein Polygon braucht mindestens 3 Punkte")
        self.cv_points = np.array(self.points, dtype=np.int32)

    def contains(self, point: Point) -> bool:
        inside_or_on_edge = cv2.pointPolygonTest(self.cv_points, (float(point[0]), float(point[1])), False) >= 0
        return inside_or_on_edge

    @property
    def centroid(self) -> Point:
        cx, cy = self.cv_points.mean(axis=0)
        return float(cx), float(cy)

    @property
    def top_point(self) -> tuple[int, int]:
        x, y = min(self.points, key=lambda p: p[1])
        return x, y
