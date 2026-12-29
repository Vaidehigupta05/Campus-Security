
from __future__ import annotations

import math
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.security.audit_log import TamperEvidentAuditLog
from src.security.validation import resolve_safe_snapshot_path


class AlertPipeline:
    """
    Handles alert deduplication, SQLite storage,
    snapshot management and audit logging.
    """

    def __init__(
        self,
        db_path: str | Path = "storage/alerts.db",
        snapshot_dir: str | Path = "storage/snapshots",
        cooldown_seconds: float = 10.0,
        audit_log: TamperEvidentAuditLog | None = None,
        snapshot_retention_days: float | None = 30.0,
    ) -> None:

        if (
            isinstance(cooldown_seconds, bool)
            or not isinstance(cooldown_seconds, (int, float))
            or not math.isfinite(cooldown_seconds)
            or cooldown_seconds < 0
        ):
            raise ValueError("Cooldown must be a non-negative finite number")

        if snapshot_retention_days is not None:
            if (
                isinstance(snapshot_retention_days, bool)
                or not isinstance(snapshot_retention_days, (int, float))
                or not math.isfinite(snapshot_retention_days)
                or snapshot_retention_days <= 0
            ):
                raise ValueError(
                    "snapshot_retention_days must be positive or None"
                )

        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.cooldown_seconds = float(cooldown_seconds)
        self.snapshot_retention_days = snapshot_retention_days
        self.audit_log = audit_log

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30)

    def _initialize_database(self) -> None:
        """Create the alerts table and indexes if they do not exist."""

        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    alert_type TEXT NOT NULL,
                    zone_name TEXT,
                    bbox TEXT,
                    speed_px_s REAL,
                    curfew_active INTEGER,
                    snapshot_path TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
                ON alerts(timestamp_utc)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_alerts_type
                ON alerts(alert_type)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_alerts_deduplication
                ON alerts(track_id, alert_type, zone_name, created_at)
            """)

    @staticmethod
    def _validate_event(event: Any) -> None:
        """Validate an engine event before processing."""

        if not isinstance(event, dict):
            raise ValueError("Each event must be a dictionary")

        required = ("timestamp_utc", "track_id", "alert_type")

        if not all(key in event for key in required):
            raise ValueError("Event is missing required fields")

        timestamp = event["timestamp_utc"]

        if not isinstance(timestamp, str):
            raise ValueError("timestamp_utc must be an ISO timestamp")

        try:
            parsed_timestamp = datetime.fromisoformat(
                timestamp.replace("Z", "+00:00")
            )
        except ValueError as exc:
            raise ValueError("Invalid timestamp_utc") from exc

        if parsed_timestamp.tzinfo is None:
            raise ValueError("timestamp_utc must include a timezone")

        track_id = event["track_id"]

        if (
            isinstance(track_id, bool)
            or not isinstance(track_id, int)
            or track_id < 0
        ):
            raise ValueError("track_id must be a non-negative integer")

        alert_type = event["alert_type"]

        if not isinstance(alert_type, str) or not alert_type.strip():
            raise ValueError("Invalid alert_type")

        if "speed_px_s" in event and event["speed_px_s"] is not None:
            speed = event["speed_px_s"]

            if (
                isinstance(speed, bool)
                or not isinstance(speed, (int, float))
                or not math.isfinite(speed)
                or speed < 0
            ):
                raise ValueError("speed_px_s must be a non-negative number")

        if event.get("bbox") is not None:
            bbox = event["bbox"]

            if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
                raise ValueError("bbox must contain four coordinates")

            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in bbox
            ):
                raise ValueError("bbox coordinates must be finite numbers")

            x1, y1, x2, y2 = bbox

            if x2 <= x1 or y2 <= y1:
                raise ValueError("bbox coordinates are invalid")

    def _is_duplicate(self, event: dict[str, Any]) -> bool:
        """
        Check the database for a recent matching alert.

        Using created_at makes cooldown survive application restarts.
        """

        if self.cooldown_seconds == 0:
            return False

        zone_name = event.get("zone_name") or ""

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT created_at
                FROM alerts
                WHERE track_id = ?
                  AND alert_type = ?
                  AND COALESCE(zone_name, '') = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (
                    event["track_id"],
                    event["alert_type"],
                    zone_name,
                ),
            ).fetchone()

        if row is None:
            return False

        try:
            previous = datetime.fromisoformat(row[0])
        except (TypeError, ValueError):
            return False

        if previous.tzinfo is None:
            previous = previous.replace(tzinfo=timezone.utc)

        elapsed = (
            datetime.now(timezone.utc) - previous.astimezone(timezone.utc)
        ).total_seconds()

        return 0 <= elapsed < self.cooldown_seconds

    @staticmethod
    def _crop_frame(
        frame: np.ndarray,
        bbox: tuple | list,
    ) -> np.ndarray:
        """Crop a frame to a validated and clamped bounding box."""

        height, width = frame.shape[:2]

        x1, y1, x2, y2 = bbox

        left = max(0, min(width, int(math.floor(x1))))
        top = max(0, min(height, int(math.floor(y1))))
        right = max(0, min(width, int(math.ceil(x2))))
        bottom = max(0, min(height, int(math.ceil(y2))))

        if right <= left or bottom <= top:
            raise ValueError("bbox does not intersect the snapshot frame")

        cropped = frame[top:bottom, left:right]

        if cropped.size == 0:
            raise ValueError("Invalid snapshot crop")

        return cropped

    def _save_snapshot(
        self,
        frame: np.ndarray | None,
        bbox: tuple | list | None = None,
    ) -> str | None:
        """Save a full-frame or bounding-box-cropped snapshot."""

        if frame is None:
            return None

        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim not in (2, 3)
            or frame.shape[0] == 0
            or frame.shape[1] == 0
        ):
            raise ValueError("Invalid snapshot frame")

        snapshot = frame

        if bbox is not None:
            snapshot = self._crop_frame(frame, bbox)

        filename = f"alert_{uuid.uuid4().hex}.jpg"

        target = resolve_safe_snapshot_path(
            self.snapshot_dir,
            filename,
        )

        if not cv2.imwrite(str(target), snapshot):
            raise RuntimeError("Failed to save alert snapshot")

        return str(target)

    def _insert_alert(
        self,
        event: dict[str, Any],
        snapshot_path: str | None,
    ) -> int:
        """Insert an alert using parameterized SQL."""

        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO alerts (
                    timestamp_utc,
                    track_id,
                    alert_type,
                    zone_name,
                    bbox,
                    speed_px_s,
                    curfew_active,
                    snapshot_path,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["timestamp_utc"],
                    event["track_id"],
                    event["alert_type"],
                    event.get("zone_name"),
                    str(event.get("bbox")),
                    event.get("speed_px_s"),
                    int(bool(event.get("curfew_active", False))),
                    snapshot_path,
                    created_at,
                ),
            )

            return int(cursor.lastrowid)

    def cleanup_old_snapshots(self) -> int:
        """
        Delete snapshots older than the configured retention period.

        Matching database records are retained, but their snapshot_path
        is set to NULL when the corresponding file is removed.
        """

        if self.snapshot_retention_days is None:
            return 0

        cutoff = time.time() - (
            self.snapshot_retention_days * 24 * 60 * 60
        )

        deleted = 0

        with self._lock:
            for path in self.snapshot_dir.glob("alert_*.jpg"):

                try:
                    safe_path = resolve_safe_snapshot_path(
                        self.snapshot_dir,
                        path.name,
                    )

                    if not safe_path.is_file():
                        continue

                    if safe_path.stat().st_mtime >= cutoff:
                        continue

                    stored_path = str(safe_path)

                    safe_path.unlink()

                    with self._connect() as conn:
                        conn.execute(
                            """
                            UPDATE alerts
                            SET snapshot_path = NULL
                            WHERE snapshot_path = ?
                            """,
                            (stored_path,),
                        )

                    deleted += 1

                except FileNotFoundError:
                    continue

        return deleted

    def process_events(
        self,
        events: list[dict[str, Any]],
        frame: np.ndarray | None = None,
        actor: str = "system",
    ) -> list[dict[str, Any]]:
        """
        Process events, remove duplicates, save snapshots,
        persist accepted alerts and append audit records.
        """

        if not isinstance(events, list):
            raise ValueError("events must be a list")

        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("actor must be a non-empty string")

        saved_alerts = []

        for event in events:

            self._validate_event(event)

            with self._lock:

                if self._is_duplicate(event):
                    continue

                snapshot_path = self._save_snapshot(
                    frame,
                    event.get("bbox"),
                )

                try:
                    alert_id = self._insert_alert(
                        event,
                        snapshot_path,
                    )

                except Exception:
                    if snapshot_path:
                        Path(snapshot_path).unlink(missing_ok=True)
                    raise

                # The database insert has succeeded at this point.
                # Do not delete the snapshot if audit logging fails,
                # because the database row already references it.
                if self.audit_log is not None:
                    self.audit_log.append(
                        actor=actor,
                        action="ALERT_RECORDED",
                        details={
                            "alert_id": alert_id,
                            "track_id": event["track_id"],
                            "alert_type": event["alert_type"],
                            "zone_name": event.get("zone_name"),
                        },
                    )

                saved_alerts.append({
                    "id": alert_id,
                    "alert_type": event["alert_type"],
                    "track_id": event["track_id"],
                    "zone_name": event.get("zone_name"),
                    "snapshot_path": snapshot_path,
                })

        self.cleanup_old_snapshots()

        return saved_alerts

    def get_alerts(
        self,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve recent alerts from SQLite."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        with self._connect() as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute(
                """
                SELECT * FROM alerts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            return [dict(row) for row in rows]
