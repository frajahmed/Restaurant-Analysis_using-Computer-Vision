"""Typed access to ``config.json``."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parent.parent
# The Docker image points RCV_CONFIG into its data volume so settings survive updates.
CONFIG_PATH = Path(os.environ.get("RCV_CONFIG", ROOT / "config.json"))


class ConfigError(ValueError):
    pass


@dataclass
class TableConfig:
    id: str
    seats: int
    polygon: list[list[int]]

    def __post_init__(self) -> None:
        self.seats = int(self.seats)
        if len(self.polygon) < 3:
            raise ConfigError(f"Tisch {self.id}: mindestens 3 Punkte nötig")
        if self.seats < 1:
            raise ConfigError(f"Tisch {self.id}: mindestens 1 Sitzplatz nötig")
        self.polygon = [[int(x), int(y)] for x, y in self.polygon]


@dataclass
class Config:
    source: str = "videos/restaurant.mp4"   # file path, webcam index ("0") or rtsp://...
    model: str = "yolo11n.pt"
    pose_model: str = "yolo11n-pose.pt"
    process_width: int = 1280

    conf: float = 0.4
    dedupe_iou: float = 0.6
    dedupe_contain: float = 0.8
    sit_ratio: float = 0.55                 # thigh/torso height ratio below which a person counts as sitting

    occupy_after_sec: float = 3.0
    free_after_sec: float = 6.0
    lock_window_sec: float = 4.0
    seats_total: int = 0                    # 0 = sum of the seats of all tables

    tables: list[TableConfig] = field(default_factory=list)

    EDITABLE_NUMBER_FIELDS: ClassVar[dict[str, type]] = {
        "process_width": int, "conf": float, "dedupe_iou": float, "dedupe_contain": float,
        "sit_ratio": float, "occupy_after_sec": float, "free_after_sec": float,
        "lock_window_sec": float, "seats_total": int,
    }
    EDITABLE_TEXT_FIELDS: ClassVar[tuple[str, ...]] = ("source", "model", "pose_model")

    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        known_keys = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known_keys and k != "tables"}
        tables = [TableConfig(**t) for t in data.get("tables", [])]
        return cls(**values, tables=tables)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str = CONFIG_PATH) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def update(self, changes: dict[str, Any]) -> None:
        """Apply values sent by the settings page. Raises :class:`ConfigError` for invalid values."""
        for key, cast in self.EDITABLE_NUMBER_FIELDS.items():
            if key in changes:
                try:
                    setattr(self, key, cast(changes[key]))
                except (TypeError, ValueError) as exc:
                    raise ConfigError(f"Ungültiger Wert für {key}: {changes[key]!r}") from exc
        for key in self.EDITABLE_TEXT_FIELDS:
            if key in changes and str(changes[key]).strip():
                setattr(self, key, str(changes[key]).strip())
        if "tables" in changes:
            self.tables = [
                TableConfig(id=str(t.get("id") or f"T{i + 1}"),
                            seats=int(t.get("seats", 4)),
                            polygon=t.get("polygon", []))
                for i, t in enumerate(changes["tables"])
            ]

    @property
    def total_seats(self) -> int:
        return self.seats_total or sum(t.seats for t in self.tables)
