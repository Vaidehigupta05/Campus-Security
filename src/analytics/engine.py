from collections import defaultdict, deque
from datetime import datetime
import math
import time as pytime
import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

from src.analytics.config import AnalyticsConfig


class CampusIntrusionEngine:
    def __init__(self, config: AnalyticsConfig | None = None):
        self.config = config or AnalyticsConfig()
        self.model = YOLO(self.config.model_path)
        self.polygon: Polygon | None = None

        self.tracks: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.config.trail_length)
        )
        self.zone_entry_time: dict[int, float | None] = defaultdict(lambda: None)

        self.set_zone(self.config.zone_points, self.config.zone_name)

    def set_zone(self, points: list[tuple[int, int]], zone_name: str | None = None):
        self.config.zone_points = points
        if zone_name:
            self.config.zone_name = zone_name
        self.polygon = Polygon(points) if len(points) >= 3 else None
        if hasattr(self, "zone_entry_time"):
            self.zone_entry_time.clear()

    def _is_curfew(self, now_dt: datetime) -> bool:
        if not self.config.curfew_enabled:
            return False
        t = now_dt.time()
        start, end = self.config.curfew_start, self.config.curfew_end
        if start <= end:
            return start <= t <= end
        return t >= start or t <= end

    def _estimate_speed_px_s(self, history: deque) -> float:
        if len(history) < 2:
            return 0.0
        x0, y0, t0 = history[0]
        x1, y1, t1 = history[-1]
        dt = max(t1 - t0, 1e-3)
        return math.hypot(x1 - x0, y1 - y0) / dt

    def process_frame(self, frame: np.ndarray, sim_time: float | None = None):
        now_wall = datetime.now()
        now_ts = sim_time if sim_time is not None else pytime.time()
        annotated = frame.copy()
        events = []

        if self.polygon is not None and len(self.config.zone_points) >= 3:
            pts_arr = np.array(self.config.zone_points, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts_arr], isClosed=True, color=(0, 0, 255), thickness=2)
            zx, zy = self.config.zone_points[0]
            cv2.putText(
                annotated,
                self.config.zone_name,
                (zx, max(20, zy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        results = self.model.track(
            frame,
            persist=True,
            tracker=self.config.tracker_config,
            classes=[0],
            conf=self.config.conf_thresh,
            verbose=False,
        )

        boxes = results[0].boxes if results else None
        if boxes is not None and boxes.id is not None and len(boxes) > 0:
            ids = boxes.id.int().tolist()
            xyxys = boxes.xyxy.cpu().numpy()

            for track_id, box in zip(ids, xyxys):
                x1, y1, x2, y2 = [int(v) for v in box]
                foot_x = 0.5 * (x1 + x2)
                foot_y = float(y2)

                self.tracks[track_id].append((foot_x, foot_y, now_ts))
                hist = self.tracks[track_id]

                in_zone = (
                    self.polygon.covers(Point(foot_x, foot_y))
                    if self.polygon is not None
                    else False
                )

                alerts_for_id = []
                if in_zone:
                    alerts_for_id.append("INTRUSION")
                    if self.zone_entry_time[track_id] is None:
                        self.zone_entry_time[track_id] = now_ts
                    dwell = now_ts - self.zone_entry_time[track_id]
                    if dwell >= self.config.loiter_seconds:
                        alerts_for_id.append("LOITERING")
                else:
                    self.zone_entry_time[track_id] = None

                speed = self._estimate_speed_px_s(hist)
                if speed >= self.config.run_px_per_sec:
                    alerts_for_id.append("RUNNING")

                if self._is_curfew(now_wall):
                    alerts_for_id.append("CURFEW_INTRUSION")

                box_color = (0, 0, 255) if alerts_for_id else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
                label = f"ID:{track_id}" + (
                    f" [{','.join(alerts_for_id)}]" if alerts_for_id else ""
                )
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2,
                )

                pts = [(int(px), int(py)) for px, py, _ in hist]
                for i in range(1, len(pts)):
                    cv2.line(annotated, pts[i - 1], pts[i], box_color, 2)

                for alert_type in alerts_for_id:
                    events.append(
                        {
                            "timestamp": now_wall.isoformat(timespec="seconds"),
                            "track_id": track_id,
                            "alert_type": alert_type,
                            "zone_name": self.config.zone_name,
                            "bbox": (x1, y1, x2, y2),
                            "speed_px_s": round(speed, 1),
                        }
                    )

        return annotated, events