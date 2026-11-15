from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .config import Config, TableConfig
from .detection import Person
from .geometry import Polygon


class TableState(str, Enum):
    """FREE → PENDING (someone arrived) → OCCUPIED after occupy_after → LEAVING when empty → FREE after free_after.
    PENDING filters out people walking past, LEAVING filters out guests who are only hidden for a moment."""

    FREE = "free"
    PENDING = "pending"
    OCCUPIED = "occupied"
    LEAVING = "leaving"

    @property
    def is_occupied(self) -> bool:
        return self in (TableState.OCCUPIED, TableState.LEAVING)


@dataclass(frozen=True)
class Visit:
    table_id: str
    start: float
    end: float
    guests: int

    @property
    def duration(self) -> float:
        return self.end - self.start


class CountSmoother:
    """The stable count only changes once a new most frequent value has held for a whole window."""

    def __init__(self, window_sec: float = 4.0):
        self.window_sec = window_sec
        self.stable_count = 0
        self.most_frequent = 0
        self._history: deque[tuple[float, int]] = deque()
        self._candidate: int | None = None
        self._candidate_since = 0.0

    @property
    def has_data(self) -> bool:
        return bool(self._history)

    def reset(self) -> None:
        self._history.clear()
        self.stable_count = self.most_frequent = 0
        self._candidate = None

    def set_stable_count(self, value: int) -> None:
        self.stable_count = value
        self._candidate = None

    def add(self, timestamp: float, count: int) -> int:
        self._history.append((timestamp, count))
        while self._history and timestamp - self._history[0][0] > self.window_sec:
            self._history.popleft()

        frequency = Counter(value for _, value in self._history)
        highest = max(frequency.values())
        # Ties go to the larger value: people get hidden far more often than they are falsely detected.
        self.most_frequent = max(value for value, n in frequency.items() if n == highest)

        if self.most_frequent == self.stable_count:
            self._candidate = None
        elif self._candidate != self.most_frequent:
            self._candidate, self._candidate_since = self.most_frequent, timestamp
        elif timestamp - self._candidate_since >= self.window_sec:
            self.stable_count, self._candidate = self.most_frequent, None
        return self.stable_count


class Table:
    def __init__(self, config: TableConfig, occupy_after: float = 3.0,
                 free_after: float = 6.0, lock_window: float = 4.0):
        self.id = config.id
        self.seats = config.seats
        self.area = Polygon(config.polygon)
        self.occupy_after = occupy_after
        self.free_after = free_after

        self.state = TableState.FREE
        self.seated_in_frame = 0
        self.guests = 0
        self.occupied_since: float | None = None

        self._smoother = CountSmoother(lock_window)
        self._presence_started: float | None = None
        self._last_seen: float | None = None
        self._largest_group = 0

    @property
    def is_occupied(self) -> bool:
        return self.state.is_occupied

    def contains(self, person: Person) -> bool:
        return self.area.contains(person.seat_point)

    def duration(self, now: float) -> float:
        return now - self.occupied_since if self.is_occupied and self.occupied_since is not None else 0.0

    def update(self, now: float, seated_count: int) -> Visit | None:
        """Returns the visit that ended in this frame, if any."""
        self.seated_in_frame = seated_count
        present = seated_count > 0
        if present:
            self._last_seen = now
            if self._presence_started is None:
                self._presence_started = now

        finished_visit = self._advance_state(now, present)
        self._update_guests(now, present)
        return finished_visit

    def _advance_state(self, now: float, present: bool) -> Visit | None:
        if self.state is TableState.FREE:
            if present:
                self.state = TableState.PENDING

        elif self.state is TableState.PENDING:
            if not present:
                self._reset()
            elif now - self._presence_started >= self.occupy_after:
                self.state = TableState.OCCUPIED
                self.occupied_since = self._presence_started
                self._smoother.set_stable_count(
                    self._smoother.most_frequent if self._smoother.has_data else self.seated_in_frame)

        elif self.state.is_occupied:
            if present:
                self.state = TableState.OCCUPIED
            else:
                self.state = TableState.LEAVING
                if now - self._last_seen >= self.free_after:
                    visit = Visit(self.id, self.occupied_since, self._last_seen, self._largest_group)
                    self._reset()
                    return visit
        return None

    def _update_guests(self, now: float, present: bool) -> None:
        # Frames where nobody is visible are skipped: a briefly hidden group is not "0 guests".
        if present or self.state is TableState.PENDING:
            self.guests = self._smoother.add(now, self.seated_in_frame)
        if self.state is TableState.FREE:
            self.guests = 0
        elif self.is_occupied:
            self.guests = max(1, self.guests)
            self._largest_group = max(self._largest_group, self.guests)

    def _reset(self) -> None:
        self.state = TableState.FREE
        self.guests = 0
        self.occupied_since = self._presence_started = None
        self._largest_group = 0
        self._smoother.reset()

    def to_dict(self, now: float) -> dict[str, Any]:
        return {
            "id": self.id,
            "seats": self.seats,
            "state": self.state.value,
            "occupied": self.is_occupied,
            "guests": self.guests if self.is_occupied else 0,
            "raw": self.seated_in_frame,
            "duration": round(self.duration(now), 1),
            "polygon": self.area.points,
        }


class TableManager:
    def __init__(self, tables: list[Table]):
        self.tables = tables

    @classmethod
    def from_config(cls, config: Config) -> "TableManager":
        return cls([Table(t, config.occupy_after_sec, config.free_after_sec, config.lock_window_sec)
                    for t in config.tables])

    def assign_to_tables(self, people: list[Person], seated_only: bool = False) -> dict[str, list[Person]]:
        """Sets ``person.table_id`` and returns the people per table id; ``seated_only`` ignores waiters."""
        people_per_table: dict[str, list[Person]] = {t.id: [] for t in self.tables}
        for person in people:
            person.table_id = None
            if seated_only and person.is_standing:
                continue
            for table in self.tables:
                if table.contains(person):
                    person.table_id = table.id
                    people_per_table[table.id].append(person)
                    break
        return people_per_table

    def update(self, now: float, people: list[Person], seated_only: bool = True) -> list[Visit]:
        """Returns the visits that ended in this frame."""
        people_per_table = self.assign_to_tables(people, seated_only)
        visits = [table.update(now, len(people_per_table[table.id])) for table in self.tables]
        return [v for v in visits if v is not None]

    @property
    def guests(self) -> int:
        return sum(t.guests for t in self.tables if t.is_occupied)

    @property
    def seated_in_frame(self) -> int:
        return sum(t.seated_in_frame for t in self.tables)

    @property
    def occupied_count(self) -> int:
        return sum(t.is_occupied for t in self.tables)

    def __len__(self) -> int:
        return len(self.tables)

    def __iter__(self):
        return iter(self.tables)
