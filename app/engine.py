from __future__ import annotations

import threading
import time
from typing import Any

from rcv.analyzer import RestaurantAnalyzer
from rcv.config import CONFIG_PATH, Config
from rcv.detection import Detector, PersonDetector
from rcv.render import Renderer
from rcv.streaming import BackgroundWorker, FrameBuffer, encode_jpeg
from rcv.tables import Visit
from rcv.video import VideoSource

from .db import Database


class Engine:
    """Runs the analysis in a background thread; the web server only reads its frames and stats."""

    SNAPSHOT_INTERVAL_SEC = 60.0
    FAILED_READS_BEFORE_RECONNECT = 10

    def __init__(self, database: Database, config_path=CONFIG_PATH):
        self.db = database
        self.config_path = config_path
        self.annotated_frames = FrameBuffer()
        self.clean_frames = FrameBuffer()

        self._worker = BackgroundWorker(self._analyse_until_stopped, name="analysis")
        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {"running": False, "error": None}
        # Loading a YOLO model takes seconds, so a restart after a settings change reuses it.
        self._detector_cache: dict[tuple[str, float], Detector] = {}

    def start(self) -> None:
        self._worker.start()

    def stop(self) -> None:
        self._worker.stop()

    def restart(self) -> None:
        self.start()

    @property
    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return dict(self._stats)

    def _set_stats(self, stats: dict[str, Any]) -> None:
        with self._stats_lock:
            self._stats = stats

    def _detector(self, config: Config) -> Detector:
        key = (config.pose_model, config.conf)
        if key not in self._detector_cache:
            self._detector_cache[key] = PersonDetector(config.pose_model, config.conf)
        return self._detector_cache[key]

    def _analyse_until_stopped(self, stop: threading.Event) -> None:
        try:
            config = Config.load(self.config_path)
            analyzer = RestaurantAnalyzer(config, detector=self._detector(config))
            source = VideoSource(config.source, config.process_width)
        except Exception as exc:  # reported in the dashboard instead of crashing the server
            self._set_stats({"running": False, "error": str(exc)})
            print(f"[Engine] Fehler: {exc}")
            return

        renderer = Renderer()
        last_snapshot = 0.0
        fps, previous_frame_time = 0.0, time.time()
        failed_reads = 0

        with source:
            while not stop.is_set():
                frame = source.read()
                if frame is None:
                    failed_reads += 1
                    if failed_reads >= self.FAILED_READS_BEFORE_RECONNECT:
                        print("[Engine] Keine Bilder – Videoquelle wird neu verbunden …")
                        source.reconnect()
                        failed_reads = 0
                    time.sleep(0.5)
                    continue
                failed_reads = 0

                video_time, wall_time = source.timestamp, time.time()
                result = analyzer.process(frame, video_time)
                for visit in result.finished_visits:
                    self.db.add_visit(self._to_wall_clock(visit, video_time, wall_time))

                self.clean_frames.put(encode_jpeg(frame, 85))
                renderer.tables(frame, analyzer.tables, video_time)
                renderer.people(frame, result.people)
                self.annotated_frames.put(encode_jpeg(frame, 75))

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(1e-6, now - previous_frame_time)   # smoothed so the display stays calm
                previous_frame_time = now

                summary = analyzer.summary(result)
                if wall_time - last_snapshot >= self.SNAPSHOT_INTERVAL_SEC:
                    self.db.add_snapshot(wall_time, summary["guests"],
                                         summary["tables_occupied"], summary["tables_total"])
                    last_snapshot = wall_time

                self._set_stats({**summary, "running": True, "error": None, "ts": wall_time,
                                 "fps": round(fps, 1), "frame_w": frame.shape[1], "frame_h": frame.shape[0]})

        with self._stats_lock:
            self._stats["running"] = False

    @staticmethod
    def _to_wall_clock(visit: Visit, video_time: float, wall_time: float) -> Visit:
        offset = wall_time - video_time
        return Visit(visit.table_id, visit.start + offset, visit.end + offset, visit.guests)
