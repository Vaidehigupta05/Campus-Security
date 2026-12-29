
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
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
    ) -> None:

        if cooldown_seconds < 0:
            raise ValueError("Cooldown cannot be negative")

        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.cooldown_seconds = float(cooldown_seconds)
        self.audit_log = audit_log

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self._last_alert_at: dict[tuple, float] = {}
        self._lock = threading.Lock()

        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize_database(self) -> None:
        """Create the alerts table if it does not exist."""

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

    def _is_duplicate(self, event: dict[str, Any]) -> bool:
        """Check whether an identical alert is inside cooldown."""

        key = (
            event["track_id"],
            event["alert_type"],
            event.get("zone_name", ""),
        )

        previous = self._last_alert_at.get(key)

        return (
            previous is not None
            and time.monotonic() - previous < self.cooldown_seconds
        )

    def _save_snapshot(
        self,
        frame: np.ndarray | None,
    ) -> str | None:
        """Save a frame using a safely resolved filename."""

        if frame is None:
            return None

        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim not in (2, 3)
        ):
            raise ValueError("Invalid snapshot frame")

        filename = f"alert_{uuid.uuid4().hex}.jpg"

        target = resolve_safe_snapshot_path(
            self.snapshot_dir,
            filename,
        )

        if not cv2.imwrite(str(target), frame):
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

    def process_events(
        self,
        events: list[dict[str, Any]],
        frame: np.ndarray | None = None,
        actor: str = "system",
    ) -> list[dict[str, Any]]:
        """
        Process engine events, remove duplicates,
        save snapshots and persist accepted alerts.
        """

        saved_alerts = []

        for event in events:

            required = (
                "timestamp_utc",
                "track_id",
                "alert_type",
            )

            if not isinstance(event, dict):
                raise ValueError("Each event must be a dictionary")

            if not all(key in event for key in required):
                raise ValueError("Event is missing required fields")

            if (
                not isinstance(event["alert_type"], str)
                or not event["alert_type"].strip()
            ):
                raise ValueError("Invalid alert_type")

            if (
                isinstance(event["track_id"], bool)
                or not isinstance(event["track_id"], int)
            ):
                raise ValueError("track_id must be an integer")

            key = (
                event["track_id"],
                event["alert_type"],
                event.get("zone_name", ""),
            )

            with self._lock:

                if self._is_duplicate(event):
                    continue

                snapshot_path = self._save_snapshot(frame)

                try:
                    alert_id = self._insert_alert(
                        event,
                        snapshot_path,
                    )

                    # Update cooldown only after successful DB insertion.
                    self._last_alert_at[key] = time.monotonic()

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

                except Exception:
                    if snapshot_path:
                        Path(snapshot_path).unlink(missing_ok=True)
                    raise

                saved_alerts.append({
                    "id": alert_id,
                    "alert_type": event["alert_type"],
                    "track_id": event["track_id"],
                    "zone_name": event.get("zone_name"),
                    "snapshot_path": snapshot_path,
                })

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
