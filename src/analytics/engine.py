from datetime import datetime, timezone
import time as pytime
import cv2
import numpy as np
from ultralytics import YOLO

from src.analytics.config import AnalyticsConfig
from src.analytics.rules import (
    BehavioralRuleEvaluator,
    is_within_curfew,
    validate_and_build_polygon,
)


class CampusIntrusionEngine:
    def __init__(self, config: AnalyticsConfig | None = None) -> None:
        self.config = config or AnalyticsConfig()
        self.model = YOLO(self.config.model_path)

        polygon = validate_and_build_polygon(self.config.zone_points)
        self.evaluator = BehavioralRuleEvaluator(
            polygon=polygon,
            intrusion_confirm_frames=self.config.intrusion_confirm_frames,
            loiter_seconds=self.config.loiter_seconds,
            lost_track_grace_sec=self.config.lost_track_grace_sec,
            run_px_per_sec=self.config.run_px_per_sec,
            trail_length=self.config.trail_length,
            stale_track_ttl_sec=self.config.stale_track_ttl_sec,
        )

    def set_zone(
        self, points: list[tuple[float, float]], zone_name: str | None = None
    ) -> None:
        polygon = validate_and_build_polygon(points)
        self.config.zone_points = list(points)
        if zone_name is not None:
            if not zone_name.strip():
                raise ValueError("zone_name must be non-empty")
            self.config.zone_name = zone_name
        self.evaluator.set_polygon(polygon)

    def process_frame(
        self,
        frame: np.ndarray,
        mono_time: float | None = None,
        now_local: datetime | None = None,
    ) -> tuple[np.ndarray, list[dict]]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            raise ValueError("frame must be a non-empty HxWxC numpy array")

        now_mono = mono_time if mono_time is not None else pytime.monotonic()
        local_dt = now_local if now_local is not None else datetime.now().astimezone()
        utc_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        self.evaluator.cleanup_stale(now_mono)
        curfew_active = is_within_curfew(
            now_local=local_dt,
            enabled=self.config.curfew_enabled,
            start=self.config.curfew_start,
            end=self.config.curfew_end,
        )

        annotated = frame.copy()
        events: list[dict] = []

        if self.evaluator.polygon is not None and len(self.config.zone_points) >= 3:
            pts_arr = np.round(np.array(self.config.zone_points, dtype=np.float32)).astype(
                np.int32
            ).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts_arr], isClosed=True, color=(0, 0, 255), thickness=2)
            zx, zy = int(self.config.zone_points[0][0]), int(self.config.zone_points[0][1])
            cv2.putText(
                annotated,
                self.config.zone_name,
                (zx, max(20, zy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        track_kwargs = {
            "persist": True,
            "tracker": self.config.tracker_config,
            "classes": [0],
            "conf": self.config.conf_thresh,
            "verbose": False,
        }
        if self.config.device is not None:
            track_kwargs["device"] = self.config.device

        results = self.model.track(frame, **track_kwargs)
        boxes = results[0].boxes if results else None

        if boxes is not None and boxes.id is not None and len(boxes) > 0:
            ids = boxes.id.int().tolist()
            xyxys = boxes.xyxy.cpu().numpy()

            for track_id, box in zip(ids, xyxys):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                foot_x = 0.5 * (float(box[0]) + float(box[2]))
                foot_y = float(box[3])

                alerts, speed_px_s, hist = self.evaluator.evaluate_track(
                    track_id=track_id,
                    foot_x=foot_x,
                    foot_y=foot_y,
                    now_mono=now_mono,
                    curfew_active=curfew_active,
                )

                color = (0, 0, 255) if alerts else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{track_id}" + (f" [{','.join(alerts)}]" if alerts else "")
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

                pts = [(int(round(px)), int(round(py))) for px, py, _ in hist]
                for i in range(1, len(pts)):
                    cv2.line(annotated, pts[i - 1], pts[i], color, 2)

                for alert_type in alerts:
                    events.append(
                        {
                            "timestamp_utc": utc_iso,
                            "track_id": track_id,
                            "alert_type": alert_type,
                            "zone_name": self.config.zone_name,
                            "bbox": (x1, y1, x2, y2),
                            "speed_px_s": speed_px_s,
                            "curfew_active": curfew_active,
                        }
                    )

        return annotated, events
