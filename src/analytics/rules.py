from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, time
import math
from typing import Iterable
from shapely.geometry import Point, Polygon
from shapely.validation import explain_validity


@dataclass
class TrackState:
    history: deque  # items: (foot_x, foot_y, mono_t)
    last_seen_mono: float
    consecutive_in_zone: int = 0
    zone_entry_mono: float | None = None
    last_in_zone_mono: float | None = None


def validate_and_build_polygon(points: Iterable[tuple[float, float]]) -> Polygon | None:
    """Validate polygon vertices and return a valid Shapely Polygon, or None if cleared."""
    pts = list(points)
    if len(pts) == 0:
        return None
    if len(pts) < 3:
        raise ValueError("A polygon zone requires at least 3 points (or 0 points to disable)")

    cleaned: list[tuple[float, float]] = []
    for pt in pts:
        if len(pt) != 2:
            raise ValueError(f"Each polygon vertex must be a (x, y) pair, got: {pt}")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Polygon coordinates must be finite numbers, got: {(x, y)}")
        cleaned.append((x, y))

    poly = Polygon(cleaned)
    if not poly.is_valid:
        raise ValueError(f"Invalid polygon geometry: {explain_validity(poly)}")
    return poly


def is_within_curfew(now_local: datetime, enabled: bool, start: time, end: time) -> bool:
    """Return True if now_local falls inside [start, end], handling midnight wrap-around."""
    if not enabled:
        return False
    current = now_local.time()
    if start == end:
        return True
    if start < end:
        return start <= current <= end
    return current >= start or current <= end


class BehavioralRuleEvaluator:
    def __init__(
        self,
        polygon: Polygon | None,
        intrusion_confirm_frames: int,
        loiter_seconds: float,
        lost_track_grace_sec: float,
        run_px_per_sec: float,
        trail_length: int,
        stale_track_ttl_sec: float,
    ) -> None:
        self.polygon = polygon
        self.intrusion_confirm_frames = intrusion_confirm_frames
        self.loiter_seconds = loiter_seconds
        self.lost_track_grace_sec = lost_track_grace_sec
        self.run_px_per_sec = run_px_per_sec
        self.trail_length = trail_length
        self.stale_track_ttl_sec = stale_track_ttl_sec
        self.tracks: dict[int, TrackState] = {}

    def set_polygon(self, polygon: Polygon | None) -> None:
        self.polygon = polygon
        for state in self.tracks.values():
            state.consecutive_in_zone = 0
            state.zone_entry_mono = None
            state.last_in_zone_mono = None

    def cleanup_stale(self, now_mono: float) -> None:
        expired = [
            tid
            for tid, st in self.tracks.items()
            if (now_mono - st.last_seen_mono) > self.stale_track_ttl_sec
        ]
        for tid in expired:
            del self.tracks[tid]

    @staticmethod
    def estimate_speed_px_per_sec(history: deque) -> float:
        if len(history) < 2:
            return 0.0
        x0, y0, t0 = history[0]
        x1, y1, t1 = history[-1]
        dt = t1 - t0
        if dt <= 1e-4:
            return 0.0
        return math.hypot(x1 - x0, y1 - y0) / dt

    def evaluate_track(
        self,
        track_id: int,
        foot_x: float,
        foot_y: float,
        now_mono: float,
        curfew_active: bool,
    ) -> tuple[list[str], float, deque]:
        if not (math.isfinite(foot_x) and math.isfinite(foot_y)):
            raise ValueError("Foot coordinates must be finite")

        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState(
                history=deque(maxlen=self.trail_length),
                last_seen_mono=now_mono,
            )

        state = self.tracks[track_id]
        state.history.append((foot_x, foot_y, now_mono))
        state.last_seen_mono = now_mono

        alerts: list[str] = []

        # 1. Restricted-zone intrusion + loitering with grace period
        if self.polygon is not None:
            raw_in_zone = bool(self.polygon.covers(Point(foot_x, foot_y)))
            if raw_in_zone:
                state.consecutive_in_zone += 1
                state.last_in_zone_mono = now_mono
                if state.zone_entry_mono is None:
                    state.zone_entry_mono = now_mono
            else:
                state.consecutive_in_zone = 0
                if (
                    state.zone_entry_mono is not None
                    and state.last_in_zone_mono is not None
                    and (now_mono - state.last_in_zone_mono) > self.lost_track_grace_sec
                ):
                    state.zone_entry_mono = None
                    state.last_in_zone_mono = None

            if state.consecutive_in_zone >= self.intrusion_confirm_frames:
                alerts.append("INTRUSION")

            if state.zone_entry_mono is not None:
                dwell = now_mono - state.zone_entry_mono
                if dwell >= self.loiter_seconds:
                    alerts.append("LOITERING")

        # 2. Abnormal speed / running check
        speed = self.estimate_speed_px_per_sec(state.history)
        if speed >= self.run_px_per_sec:
            alerts.append("RUNNING")

        # 3. After-hours curfew check
        if curfew_active:
            alerts.append("CURFEW_INTRUSION")

        return alerts, round(speed, 1), state.history
