from pathlib import Path
import json
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.security.audit_log import TamperEvidentAuditLog
from src.security.integrity import compute_sha256, verify_sha256
from src.security.validation import clamp_polygon_to_frame, resolve_safe_snapshot_path


def test_sha256_verification(tmp_path: Path):
    artifact = tmp_path / "weights.bin"
    artifact.write_bytes(b"fake-model-weights")
    digest = compute_sha256(artifact)
    verify_sha256(artifact, digest)

    with pytest.raises(ValueError):
        verify_sha256(artifact, "0" * 64)


def test_snapshot_path_traversal_blocked(tmp_path: Path):
    safe = resolve_safe_snapshot_path(tmp_path / "snaps", "alert_1.jpg")
    assert safe.parent == (tmp_path / "snaps").resolve()

    with pytest.raises(ValueError):
        resolve_safe_snapshot_path(tmp_path / "snaps", "../secret.txt")


def test_polygon_clamping():
    pts = clamp_polygon_to_frame([(-20, 10), (900, 500), (300, 700)], width=640, height=480)
    assert pts == [(0.0, 10.0), (639.0, 479.0), (300.0, 479.0)]


def test_audit_log_detects_tampering(tmp_path: Path):
    log = TamperEvidentAuditLog(tmp_path / "audit.jsonl")
    log.append("system", "ZONE_UPDATED", {"zone": "ServerRoom"})
    log.append("operator_1", "CURFEW_ENABLED", {"enabled": True})

    ok, _ = log.verify()
    assert ok

    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["details"]["zone"] = "MainGate"
    lines[0] = json.dumps(tampered)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok_after, reason = log.verify()
    assert not ok_after
    assert "hash mismatch" in reason
