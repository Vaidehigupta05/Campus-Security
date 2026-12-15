from dataclasses import dataclass, field
from datetime import time


@dataclass
class AnalyticsConfig:
    model_path: str = "yolov8n.pt"
    conf_thresh: float = 0.35
    tracker_config: str = "bytetrack.yaml"

    # Restricted polygon zone: list of (x, y) pixel points
    zone_name: str = "Restricted Zone"
    zone_points: list[tuple[int, int]] = field(
        default_factory=lambda: [(200, 200), (600, 200), (600, 500), (200, 500)]
    )

    # Anomaly thresholds
    loiter_seconds: float = 10.0
    run_px_per_sec: float = 260.0
    trail_length: int = 45

    # After-hours curfew window (e.g., 22:00 to 06:00)
    curfew_enabled: bool = False
    curfew_start: time = time(22, 0)
    curfew_end: time = time(6, 0)