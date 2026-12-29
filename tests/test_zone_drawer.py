
import json

import pytest

from src.ui.zone_drawer import (
    finalize_zone_points,
    save_zone_config,
)
from src.security.audit_log import TamperEvidentAuditLog


def test_preview_scaling_and_clamping():
    raw_points = [
        (-5, 5),
        (50, 5),
        (50, 60),
        (-5, 60),
    ]

    result = finalize_zone_points(
        raw_points,
        frame_width=200,
        frame_height=100,
        preview_size=(100, 50),
    )

    assert result == [
        (0.0, 10.0),
        (100.0, 10.0),
        (100.0, 99.0),
        (0.0, 99.0),
    ]


def test_reject_polygon_with_less_than_three_vertices():
    with pytest.raises(ValueError, match="at least 3"):
        finalize_zone_points(
            [(10, 10), (50, 50)],
            frame_width=100,
            frame_height=100,
        )


def test_reject_self_intersecting_polygon():
    points = [
        (10, 10),
        (90, 90),
        (10, 90),
        (90, 10),
    ]

    with pytest.raises(ValueError, match="Invalid polygon geometry"):
        finalize_zone_points(
            points,
            frame_width=100,
            frame_height=100,
        )


def test_reject_path_traversal_zone_name(tmp_path):
    audit_log = TamperEvidentAuditLog(
        tmp_path / "audit.jsonl"
    )

    with pytest.raises(ValueError, match="Invalid zone_name"):
        save_zone_config(
            storage_dir=tmp_path / "storage",
            zone_name="../../etc",
            points=[
                (10, 10),
                (90, 10),
                (90, 90),
                (10, 90),
            ],
            frame_size=(100, 100),
            actor="member_b",
            audit_log=audit_log,
        )


def test_save_zone_and_verify_audit(tmp_path):
    storage_dir = tmp_path / "storage"

    audit_log = TamperEvidentAuditLog(
        tmp_path / "audit.jsonl"
    )

    points = [
        (10, 10),
        (90, 10),
        (90, 90),
        (10, 90),
    ]

    saved_path = save_zone_config(
        storage_dir=storage_dir,
        zone_name="ServerRoom",
        points=points,
        frame_size=(100, 100),
        actor="member_b",
        audit_log=audit_log,
    )

    assert saved_path.exists()

    payload = json.loads(
        saved_path.read_text(encoding="utf-8")
    )

    assert payload["zone_name"] == "ServerRoom"
    assert payload["frame_width"] == 100
    assert payload["frame_height"] == 100
    assert len(payload["points"]) == 4

    valid, message = audit_log.verify()

    assert valid is True
    assert message == "verified_1_entries"


def test_saved_zone_has_expected_audit_action(tmp_path):
    audit_path = tmp_path / "audit.jsonl"

    audit_log = TamperEvidentAuditLog(audit_path)

    save_zone_config(
        storage_dir=tmp_path / "storage",
        zone_name="RestrictedArea",
        points=[
            (10, 10),
            (80, 10),
            (80, 80),
            (10, 80),
        ],
        frame_size=(100, 100),
        actor="member_b",
        audit_log=audit_log,
    )

    entries = [
        json.loads(line)
        for line in audit_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert entries[-1]["action"] == "ZONE_SAVED"
    assert entries[-1]["actor"] == "member_b"
    assert entries[-1]["details"]["zone_name"] == "RestrictedArea"
