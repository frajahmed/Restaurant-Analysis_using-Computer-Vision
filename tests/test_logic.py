"""Logic tests without YOLO or PyTorch: python main.py test"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcv import (  # noqa: E402
    Box, Config, ConfigError, CountSmoother, DuplicateFilter, Keypoint, Person, Polygon, Posture,
    PostureClassifier, RestaurantAnalyzer, Table, TableConfig, TableManager, TableState,
    VideoSource, format_duration,
)


def visible_keypoints(points: dict[int, tuple[float, float]]) -> np.ndarray:
    keypoints = np.zeros((17, 3))
    for index, (x, y) in points.items():
        keypoints[index] = (x, y, 0.9)
    return keypoints


def square_table(table_id="T1", seats=4, size=300) -> TableConfig:
    return TableConfig(table_id, seats, [[0, 0], [size, 0], [size, size], [0, size]])


class FakeDetector:
    def __init__(self, people):
        self.people = people

    def detect(self, _frame):
        return list(self.people)


def run_for(table: Table, clock: list, seconds: float, seated_count: int) -> list:
    finished_visits = []
    for _ in range(int(seconds * 10)):
        clock[0] += 0.1
        visit = table.update(clock[0], seated_count)
        if visit:
            finished_visits.append(visit)
    return finished_visits


def test_box_metrics():
    a, b = Box(0, 0, 10, 10), Box(5, 0, 15, 10)
    assert a.area == 100 and a.intersection_area(b) == 50
    assert abs(a.iou(b) - 50 / 150) < 1e-9
    assert Box(2, 2, 4, 4).fraction_inside(a) == 1.0


def test_polygon_contains():
    polygon = Polygon([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert polygon.contains((5, 5)) and not polygon.contains((20, 5))
    assert polygon.centroid == (5.0, 5.0)


def test_duplicate_filter_keeps_most_confident_box_per_person():
    full_body = Person(Box(100, 100, 200, 400), 0.9)
    near_copy = Person(Box(105, 102, 198, 395), 0.6)
    upper_body_only = Person(Box(110, 100, 190, 220), 0.5)
    other_person = Person(Box(500, 100, 600, 400), 0.8)
    kept = DuplicateFilter().remove_duplicates([full_body, near_copy, upper_body_only, other_person])
    assert kept == [full_body, other_person]


def test_posture_classifier():
    classifier = PostureClassifier()
    sitting = Person(Box(0, 0, 100, 160), 0.9, visible_keypoints({
        Keypoint.LEFT_SHOULDER: (30, 20), Keypoint.RIGHT_SHOULDER: (70, 20),
        Keypoint.LEFT_HIP: (35, 100), Keypoint.RIGHT_HIP: (65, 100),
        Keypoint.LEFT_KNEE: (20, 115), Keypoint.RIGHT_KNEE: (80, 115)}))
    standing = Person(Box(0, 0, 60, 300), 0.9, visible_keypoints({
        Keypoint.LEFT_SHOULDER: (20, 40), Keypoint.RIGHT_SHOULDER: (40, 40),
        Keypoint.LEFT_HIP: (22, 140), Keypoint.RIGHT_HIP: (38, 140),
        Keypoint.LEFT_KNEE: (22, 210), Keypoint.RIGHT_KNEE: (38, 210),
        Keypoint.LEFT_ANKLE: (22, 290), Keypoint.RIGHT_ANKLE: (38, 290)}))
    without_pose = Person(Box(0, 0, 60, 300), 0.9)
    assert classifier.classify(sitting) is Posture.SITTING
    assert classifier.classify(standing) is Posture.STANDING
    assert classifier.classify(without_pose) is Posture.UNKNOWN


def test_waiters_are_not_assigned_to_tables():
    manager = TableManager.from_config(Config(tables=[square_table()]))
    guest = Person(Box(100, 50, 200, 250), 0.9)
    passer_by = Person(Box(500, 50, 600, 250), 0.9)
    waiter = Person(Box(100, 50, 200, 250), 0.9, posture=Posture.STANDING)
    people_per_table = manager.assign_to_tables([guest, passer_by, waiter], seated_only=True)
    assert people_per_table["T1"] == [guest]
    assert guest.table_id == "T1" and passer_by.table_id is None and waiter.table_id is None


def test_smoother_ignores_flicker_but_accepts_lasting_change():
    smoother = CountSmoother(window_sec=2.0)
    smoother.set_stable_count(3)
    t = 0.0
    for frame in range(40):
        t += 0.1
        one_guest_hidden = frame % 5 == 0
        smoother.add(t, 2 if one_guest_hidden else 3)
    assert smoother.stable_count == 3
    for _ in range(40):
        t += 0.1
        smoother.add(t, 2)
    assert smoother.stable_count == 2


def test_table_lifecycle():
    table = Table(square_table(), occupy_after=3, free_after=5, lock_window=2)
    clock = [0.0]

    run_for(table, clock, seconds=1, seated_count=1)
    assert table.state is TableState.PENDING
    run_for(table, clock, seconds=2, seated_count=0)
    assert table.state is TableState.FREE, "walking past must not occupy the table"

    run_for(table, clock, seconds=4, seated_count=2)
    assert table.state is TableState.OCCUPIED and table.guests == 2
    run_for(table, clock, seconds=60, seated_count=2)
    run_for(table, clock, seconds=2, seated_count=0)
    assert table.is_occupied, "briefly hidden guests must keep the table occupied"

    run_for(table, clock, seconds=30, seated_count=2)
    finished_visits = run_for(table, clock, seconds=6, seated_count=0)
    assert table.state is TableState.FREE and len(finished_visits) == 1
    assert finished_visits[0].guests == 2 and 95 < finished_visits[0].duration < 100


def test_video_timestamp_keeps_increasing_when_looping():
    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "short.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
        for _ in range(10):
            writer.write(np.zeros((240, 320, 3), np.uint8))
        writer.release()

        with VideoSource(path, width=320) as source:
            timestamps = []
            for _ in range(35):
                assert source.read() is not None
                timestamps.append(source.timestamp)
    assert all(later > earlier for earlier, later in zip(timestamps, timestamps[1:]))


def test_analyzer_pipeline():
    config = Config(tables=[square_table(seats=4)], occupy_after_sec=1, free_after_sec=1)
    guest = Person(Box(50, 50, 120, 250), 0.9)
    duplicate_of_guest = Person(Box(52, 52, 118, 248), 0.6)
    second_guest = Person(Box(180, 60, 250, 260), 0.8)
    analyzer = RestaurantAnalyzer(config, detector=FakeDetector([guest, duplicate_of_guest, second_guest]))
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(30):
        result = analyzer.process(frame, i * 0.1)
    assert len(result.people) == 2
    summary = analyzer.summary(result)
    assert summary["guests"] == 2 and summary["tables_occupied"] == 1 and summary["capacity"] == 0.5


def test_config_roundtrip_and_validation():
    config = Config(tables=[square_table()])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.json"
        config.save(path)
        assert Config.load(path) == config
        assert json.loads(path.read_text())["tables"][0]["id"] == "T1"
    config.update({"conf": "0.5", "tables": [{"seats": 2, "polygon": [[0, 0], [1, 0], [1, 1]]}]})
    assert config.conf == 0.5 and config.tables[0].id == "T1" and config.total_seats == 2
    try:
        config.update({"conf": "abc"})
        raise AssertionError("ConfigError expected")
    except ConfigError:
        pass


def test_format_duration():
    assert format_duration(65) == "1:05" and format_duration(3725) == "1:02:05"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("OK ", name)
    print(f"\n{len(tests)} Tests bestanden.")
