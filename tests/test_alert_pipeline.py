
import time
import numpy as np
import pytest

from src.alerts.pipeline import AlertPipeline
from src.security.audit_log import TamperEvidentAuditLog


def sample_event():
    return {
        "timestamp_utc": "2026-12-25T10:00:00+00:00",
        "track_id": 1,
        "alert_type": "INTRUSION",
        "zone_name": "BusSampleZone",
        "bbox": (10, 20, 100, 200),
        "speed_px_s": 120.5,
        "curfew_active": False,
    }


def test_alert_saved_to_database(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
    )

    result = pipeline.process_events([sample_event()])

    assert len(result) == 1
    assert result[0]["alert_type"] == "INTRUSION"

    alerts = pipeline.get_alerts()

    assert len(alerts) == 1
    assert alerts[0]["track_id"] == 1


def test_duplicate_alert_blocked(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
        cooldown_seconds=10,
    )

    event = sample_event()

    first = pipeline.process_events([event])
    second = pipeline.process_events([event])

    assert len(first) == 1
    assert len(second) == 0
    assert len(pipeline.get_alerts()) == 1


def test_alert_allowed_after_cooldown(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
        cooldown_seconds=0.05,
    )

    event = sample_event()

    first = pipeline.process_events([event])

    time.sleep(0.1)

    second = pipeline.process_events([event])

    assert len(first) == 1
    assert len(second) == 1
    assert len(pipeline.get_alerts()) == 2


def test_snapshot_saved_successfully(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    result = pipeline.process_events(
        [sample_event()],
        frame=frame,
    )

    snapshot_path = result[0]["snapshot_path"]

    assert snapshot_path is not None
    assert pipeline.snapshot_dir.joinpath(
        snapshot_path.split("/")[-1].split("\\")[-1]
    ).exists()


def test_audit_log_records_alert(tmp_path):
    audit_log = TamperEvidentAuditLog(
        tmp_path / "audit.jsonl"
    )

    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
        audit_log=audit_log,
    )

    pipeline.process_events(
        [sample_event()],
        actor="member_b",
    )

    valid, message = audit_log.verify()

    assert valid is True
    assert message == "verified_1_entries"


def test_invalid_event_rejected(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
    )

    with pytest.raises(ValueError):
        pipeline.process_events([
            {"track_id": 1}
        ])


def test_invalid_snapshot_rejected(tmp_path):
    pipeline = AlertPipeline(
        db_path=tmp_path / "alerts.db",
        snapshot_dir=tmp_path / "snapshots",
    )

    with pytest.raises(ValueError, match="Invalid snapshot"):
        pipeline.process_events(
            [sample_event()],
            frame=np.array([]),
        )
def test_duplicate_cooldown_persists_after_restart(tmp_path):
    db_path = tmp_path / "alerts.db"
    snapshot_dir = tmp_path / "snapshots"

    first_pipeline = AlertPipeline(
        db_path=db_path,
        snapshot_dir=snapshot_dir,
        cooldown_seconds=10,
    )

    first = first_pipeline.process_events([sample_event()])

    second_pipeline = AlertPipeline(
        db_path=db_path,
        snapshot_dir=snapshot_dir,
        cooldown_seconds=10,
    )

    second = second_pipeline.process_events([sample_event()])

    assert len(first) == 1
    assert len(second) == 0
    assert len(second_pipeline.get_alerts()) == 1