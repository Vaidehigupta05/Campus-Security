from datetime import datetime, time
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.rules import (
    BehavioralRuleEvaluator,
    is_within_curfew,
    validate_and_build_polygon,
)


def test_polygon_validation_and_containment():
    poly = validate_and_build_polygon([(100, 100), (300, 100), (300, 300), (100, 300)])
    assert poly is not None
    assert poly.covers(poly.centroid)
    assert not poly.covers(
        __import__("shapely.geometry", fromlist=["Point"]).Point(50, 50)
    )

    with pytest.raises(ValueError):
        validate_and_build_polygon([(10, 10), (20, 20)])


def test_intrusion_confirmation_and_loitering():
    poly = validate_and_build_polygon([(0, 0), (200, 0), (200, 200), (0, 200)])
    ev = BehavioralRuleEvaluator(
        polygon=poly,
        intrusion_confirm_frames=2,
        loiter_seconds=5.0,
        lost_track_grace_sec=1.0,
        run_px_per_sec=500.0,
        trail_length=20,
        stale_track_ttl_sec=30.0,
    )

    # Frame 1 inside zone: confirmed only after 2nd consecutive frame
    a1, _, _ = ev.evaluate_track(1, 100.0, 100.0, now_mono=10.0, curfew_active=False)
    assert "INTRUSION" not in a1

    a2, _, _ = ev.evaluate_track(1, 100.0, 100.0, now_mono=10.2, curfew_active=False)
    assert "INTRUSION" in a2
    assert "LOITERING" not in a2

    # After 5.0s elapsed from entry (10.0 -> 15.0+), LOITERING triggers
    a3, _, _ = ev.evaluate_track(1, 100.0, 100.0, now_mono=15.1, curfew_active=False)
    assert "LOITERING" in a3


def test_running_speed_and_curfew_overnight():
    ev = BehavioralRuleEvaluator(
        polygon=None,
        intrusion_confirm_frames=1,
        loiter_seconds=10.0,
        lost_track_grace_sec=1.0,
        run_px_per_sec=200.0,
        trail_length=20,
        stale_track_ttl_sec=30.0,
    )

    ev.evaluate_track(7, 10.0, 10.0, now_mono=1.0, curfew_active=False)
    alerts, speed, _ = ev.evaluate_track(7, 310.0, 10.0, now_mono=2.0, curfew_active=True)
    assert speed == 300.0
    assert "RUNNING" in alerts
    assert "CURFEW_INTRUSION" in alerts

    night_dt = datetime(2026, 12, 17, 23, 30)
    assert is_within_curfew(night_dt, True, time(22, 0), time(6, 0))
    day_dt = datetime(2026, 12, 17, 14, 0)
    assert not is_within_curfew(day_dt, True, time(22, 0), time(6, 0))
