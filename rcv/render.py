from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

from .detection import SKELETON_BONES, Person
from .geometry import Box, Polygon
from .tables import Table, TableState

BGR = Sequence[int]


class Color:
    # OpenCV expects BGR, not RGB.
    GREEN = (80, 200, 120)
    RED = (60, 60, 230)
    YELLOW = (0, 200, 255)
    ORANGE = (0, 140, 255)
    GREY = (160, 160, 160)
    WHITE = (255, 255, 255)
    DARK = (25, 25, 25)
    MAGENTA = (255, 0, 255)
    CYAN = (255, 200, 0)


def format_duration(seconds: float) -> str:
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


class Renderer:
    FONT = cv2.FONT_HERSHEY_SIMPLEX

    STATE_COLORS = {
        TableState.FREE: Color.GREEN,
        TableState.PENDING: Color.YELLOW,
        TableState.OCCUPIED: Color.RED,
        TableState.LEAVING: Color.ORANGE,
    }
    STATE_LABELS = {
        TableState.FREE: "frei",
        TableState.PENDING: "wartet",
        TableState.OCCUPIED: "belegt",
        TableState.LEAVING: "geht?",
    }

    def label(self, frame: np.ndarray, text: str, origin: Sequence[float],
              color: BGR = Color.GREEN, scale: float = 0.55) -> None:
        (w, h), _ = cv2.getTextSize(text, self.FONT, scale, 1)
        x, y = int(origin[0]), int(max(origin[1], h + 4))
        cv2.rectangle(frame, (x, y - h - 4), (x + w + 6, y + 4), color, -1)
        cv2.putText(frame, text, (x + 3, y), self.FONT, scale, Color.DARK, 1, cv2.LINE_AA)

    def box(self, frame: np.ndarray, box: Box, color: BGR = Color.GREEN, text: str | None = None) -> None:
        x1, y1, x2, y2 = box.as_int()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if text:
            self.label(frame, text, (x1, y1 - 6), color)

    def polygon(self, frame: np.ndarray, polygon: Polygon, color: BGR, fill_opacity: float = 0.22) -> None:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon.cv_points], color)
        cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, frame)
        cv2.polylines(frame, [polygon.cv_points], True, color, 2)

    def panel(self, frame: np.ndarray, lines: Iterable[str], origin: tuple[int, int] = (12, 12)) -> int:
        """Returns the panel's bottom y, so callers can draw below it."""
        lines = list(lines)
        padding, line_height = 10, 26
        width = max(cv2.getTextSize(line, self.FONT, 0.65, 2)[0][0] for line in lines) + 2 * padding
        height = line_height * len(lines) + padding
        x, y = origin
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), Color.DARK, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (x + padding, y + padding + 16 + i * line_height),
                        self.FONT, 0.65, Color.WHITE, 2, cv2.LINE_AA)
        return y + height

    def progress_bar(self, frame: np.ndarray, fraction: float, origin: tuple[int, int] = (12, 80),
                     size: tuple[int, int] = (260, 14)) -> None:
        x, y = origin
        w, h = size
        color = Color.GREEN if fraction < 0.6 else Color.YELLOW if fraction < 0.9 else Color.RED
        cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
        cv2.rectangle(frame, (x, y), (x + int(w * min(max(fraction, 0.0), 1.0)), y + h), color, -1)

    def person(self, frame: np.ndarray, person: Person, show_seat_point: bool = True) -> None:
        if person.is_standing:
            self.box(frame, person.box, Color.GREY, "steht")
        else:
            self.box(frame, person.box, Color.YELLOW if person.table_id else Color.GREEN, person.table_id)
        if show_seat_point:
            x, y = person.seat_point
            cv2.circle(frame, (int(x), int(y)), 4, Color.MAGENTA, -1)

    def people(self, frame: np.ndarray, people: Iterable[Person]) -> None:
        for p in people:
            self.person(frame, p)

    def skeleton(self, frame: np.ndarray, person: Person) -> None:
        for a, b in SKELETON_BONES:
            pa, pb = person.keypoint(a), person.keypoint(b)
            if pa and pb:
                cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), Color.CYAN, 2)

    def table(self, frame: np.ndarray, table: Table, now: float,
              show_guests: bool = True, show_timer: bool = True) -> None:
        color = self.STATE_COLORS[table.state]
        self.polygon(frame, table.area, color)
        parts = [table.id, self.STATE_LABELS[table.state]]
        if show_guests and table.is_occupied:
            parts.append(f"{table.guests}/{table.seats} P")
        if show_timer and table.is_occupied:
            parts.append(format_duration(table.duration(now)))
        x, y = table.area.top_point
        self.label(frame, " | ".join(parts), (x, y - 8), color)

    def tables(self, frame: np.ndarray, tables: Iterable[Table], now: float, **options) -> None:
        for t in tables:
            self.table(frame, t, now, **options)


class Window:
    QUIT_KEYS = (ord("q"), 27)

    def __init__(self, title: str):
        self.title = title

    def show(self, frame: np.ndarray) -> bool:
        """Returns False once the user pressed q or ESC."""
        cv2.imshow(self.title, frame)
        return (cv2.waitKey(1) & 0xFF) not in self.QUIT_KEYS

    def close(self) -> None:
        cv2.destroyWindow(self.title)

    def __enter__(self) -> "Window":
        return self

    def __exit__(self, *_exc) -> None:
        cv2.destroyAllWindows()
