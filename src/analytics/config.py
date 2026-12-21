from dataclasses import dataclass, field
from datetime import time


@dataclass
class AnalyticsConfig:
    model_path: str = "yolov8n.pt"
    conf_thresh: float = 0.35
    tracker_config: str = "bytetrack.yaml"
    device: str | int | None = None  # e.g. 0, "cuda:0", or "cpu"

    # Restricted polygon zone: list of (x, y) pixel vertices
    zone_name: str = "Restricted Zone"
    zone_points: list[tuple[float, float]] = field(
        default_factory=lambda: [(200.0, 200.0), (600.0, 200.0), (600.0, 500.0), (200.0, 500.0)]
    )

    # Anti-flicker & anomaly parameters
    intrusion_confirm_frames: int = 3
    loiter_seconds: float = 10.0
    lost_track_grace_sec: float = 1.0
    run_px_per_sec: float = 260.0
    trail_length: int = 45
    stale_track_ttl_sec: float = 15.0

    # After-hours curfew window (supports overnight wrap-around like 22:00 -> 06:00)
    curfew_enabled: bool = False
    curfew_start: time = time(22, 0)
    curfew_end: time = time(6, 0)

    def __post_init__(self) -> None:
        if not 0.0 < self.conf_thresh < 1.0:
            raise ValueError("conf_thresh must be strictly between 0.0 and 1.0")
        if self.intrusion_confirm_frames < 1:
            raise ValueError("intrusion_confirm_frames must be >= 1")
        if self.loiter_seconds <= 0:
            raise ValueError("loiter_seconds must be > 0")
        if self.lost_track_grace_sec < 0:
            raise ValueError("lost_track_grace_sec must be >= 0")
        if self.run_px_per_sec <= 0:
            raise ValueError("run_px_per_sec must be > 0")
        if self.trail_length < 2:
            raise ValueError("trail_length must be >= 2")
        if self.stale_track_ttl_sec <= 0:
            raise ValueError("stale_track_ttl_sec must be > 0")
        if not self.zone_name or not self.zone_name.strip():
            raise ValueError("zone_name must be a non-empty string")
