"""Step 3.3 – store visits in SQLite and read reports back, here with random demo data in demo.db."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.db import Database  # noqa: E402
from rcv.tables import Visit  # noqa: E402


class DatabaseDemo:
    def __init__(self, path: Path):
        self.db = Database(path)

    def fill_with_random_data(self, visit_count: int = 20, hours: int = 6) -> None:
        self.db.clear()
        now = time.time()
        for _ in range(visit_count):
            start = now - random.randint(600, hours * 3600)
            self.db.add_visit(Visit(f"T{random.randint(1, 3)}", start,
                                    start + random.randint(900, 5400), random.randint(1, 4)))
        for minutes_ago in range(0, hours * 60, 5):
            self.db.add_snapshot(now - minutes_ago * 60, random.randint(0, 10), random.randint(0, 3), 3)

    def print_reports(self) -> None:
        print("Heute:", self.db.today_summary())
        print("\nLetzte 5 Besuche:")
        for v in self.db.recent_visits(5):
            started = time.strftime("%H:%M", time.localtime(v["start_ts"]))
            print(f"  {v['table_id']}  {started}  {v['duration'] / 60:5.1f} min  {v['guests']} Gäste")
        print("\nPro Stunde:")
        for h in self.db.hourly():
            if h["avg_guests"] or h["visits"]:
                print(f"  {h['hour']:02d}:00  Ø {h['avg_guests']:4.1f} Gäste  {h['visits']} Besuche")


if __name__ == "__main__":
    demo = DatabaseDemo(ROOT / "demo.db")
    demo.fill_with_random_data()
    demo.print_reports()
