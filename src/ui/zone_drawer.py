
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.analytics.rules import validate_and_build_polygon
from src.security.audit_log import TamperEvidentAuditLog
from src.security.validation import (
    clamp_polygon_to_frame,
    resolve_safe_snapshot_path,
    validate_identifier,
)


def finalize_zone_points(
    raw_points: list[tuple[float, float]],
    frame_width: int,
    frame_height: int,
    preview_size: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    """Scale preview coordinates, clamp and validate polygon geometry."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame width and height must be positive")

    if len(raw_points) < 3:
        raise ValueError("A polygon requires at least 3 vertices")

    points = []

    for point in raw_points:
        if len(point) != 2:
            raise ValueError("Each vertex must contain exactly (x, y)")

        x, y = float(point[0]), float(point[1])
        points.append((x, y))

    if preview_size is not None:
        preview_width, preview_height = preview_size

        if preview_width <= 0 or preview_height <= 0:
            raise ValueError("Preview dimensions must be positive")

        scale_x = frame_width / float(preview_width)
        scale_y = frame_height / float(preview_height)

        points = [
            (x * scale_x, y * scale_y)
            for x, y in points
        ]

    clamped_points = clamp_polygon_to_frame(
        points,
        width=frame_width,
        height=frame_height,
    )

    validate_and_build_polygon(clamped_points)

    return clamped_points


def save_zone_config(
    storage_dir: Path,
    zone_name: str,
    points: list[tuple[float, float]],
    frame_size: tuple[int, int],
    actor: str,
    audit_log: TamperEvidentAuditLog,
) -> Path:
    """Validate and save zone JSON, then append an audit entry."""

    safe_name = validate_identifier(zone_name, "zone_name")

    frame_width, frame_height = frame_size

    clamped_points = finalize_zone_points(
        points,
        frame_width,
        frame_height,
    )

    target = resolve_safe_snapshot_path(
        storage_dir,
        f"zone_{safe_name}.json",
    )

    payload = {
        "zone_name": zone_name,
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "points": [
            [float(x), float(y)]
            for x, y in clamped_points
        ],
    }

    target.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    audit_log.append(
        actor=actor,
        action="ZONE_SAVED",
        details={
            "zone_name": zone_name,
            "file": target.name,
            "vertex_count": len(clamped_points),
        },
    )

    return target


def draw_zone_interactive(
    frame: np.ndarray,
    window_name: str = "Draw Restricted Zone",
    preview_size: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    """
    Interactive OpenCV polygon drawer.

    Controls:
        Left click = Add vertex
        U          = Undo last vertex
        R          = Reset polygon
        Enter      = Finish polygon
        Esc        = Cancel
    """

    if (
        frame is None
        or not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim != 3
    ):
        raise ValueError("frame must be a non-empty HxWxC image")

    frame_height, frame_width = frame.shape[:2]

    if preview_size is None:
        preview_width = frame_width
        preview_height = frame_height
    else:
        preview_width, preview_height = preview_size

        if preview_width <= 0 or preview_height <= 0:
            raise ValueError("Preview dimensions must be positive")

    if (preview_width, preview_height) == (frame_width, frame_height):
        display_frame = frame.copy()
    else:
        display_frame = cv2.resize(
            frame,
            (preview_width, preview_height),
            interpolation=cv2.INTER_AREA,
        )

    clicks: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((float(x), float(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            canvas = display_frame.copy()

            if clicks:
                points_array = (
                    np.round(np.array(clicks, dtype=np.float32))
                    .astype(np.int32)
                    .reshape((-1, 1, 2))
                )

                cv2.polylines(
                    canvas,
                    [points_array],
                    isClosed=len(clicks) >= 3,
                    color=(0, 255, 255),
                    thickness=2,
                )

                for idx, (px, py) in enumerate(clicks):
                    cv2.circle(
                        canvas,
                        (int(px), int(py)),
                        5,
                        (0, 0, 255),
                        -1,
                    )

                    cv2.putText(
                        canvas,
                        str(idx + 1),
                        (int(px) + 6, int(py) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )

            cv2.imshow(window_name, canvas)

            key = cv2.waitKey(20) & 0xFF

            if key == ord("u") and clicks:
                clicks.pop()

            elif key == ord("r"):
                clicks.clear()

            elif key in (13, 10):
                try:
                    return finalize_zone_points(
                        clicks,
                        frame_width,
                        frame_height,
                        preview_size=(preview_width, preview_height),
                    )
                except ValueError as exc:
                    print(f"[zone_drawer] Invalid polygon: {exc}")

            elif key == 27:
                return []

    finally:
        cv2.destroyWindow(window_name)
