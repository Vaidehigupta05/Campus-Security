
from pathlib import Path

import cv2

from src.ui.zone_drawer import (
    draw_zone_interactive,
    save_zone_config,
)
from src.security.audit_log import TamperEvidentAuditLog


def main():
    # 1. Load the EPFL campus video
    video_path = Path("samples/campus_security_test.avi")

    if not video_path.exists():
        raise FileNotFoundError(
            f"Campus video not found: {video_path}"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open EPFL campus video")

    # 2. Extract a frame at 30 seconds
    cap.set(cv2.CAP_PROP_POS_MSEC, 30000)

    success, frame = cap.read()
    cap.release()

    if not success or frame is None:
        raise RuntimeError("Could not extract the 30-second video frame")

    frame_height, frame_width = frame.shape[:2]

    print(f"EPFL frame loaded: {frame_width} x {frame_height}")

    # 3. Calculate preview size while preserving aspect ratio
    max_width = 1000
    max_height = 700

    scale = min(
        max_width / frame_width,
        max_height / frame_height,
        1.0,
    )

    preview_width = max(1, int(frame_width * scale))
    preview_height = max(1, int(frame_height * scale))

    # 4. Open interactive polygon drawer
    print("\nDraw your EPFL restricted zone:")
    print("Left click : Add vertex")
    print("U          : Undo")
    print("R          : Reset")
    print("Enter      : Finish")
    print("Esc        : Cancel")

    points = draw_zone_interactive(
        frame,
        window_name="Campus Security - EPFL Zone Drawer",
        preview_size=(preview_width, preview_height),
    )

    if not points:
        print("\nDrawing cancelled or no valid polygon returned.")
        return

    # 5. Display final coordinates
    print("\nFinal EPFL polygon coordinates:")

    for index, (x, y) in enumerate(points, start=1):
        print(f"Point {index}: ({x:.2f}, {y:.2f})")

    # 6. Save EPFL zone separately
    storage_dir = Path("storage/zones")
    audit_log = TamperEvidentAuditLog("storage/audit.jsonl")

    saved_path = save_zone_config(
        storage_dir=storage_dir,
        zone_name="EPFLCampusZone",
        points=points,
        frame_size=(frame_width, frame_height),
        actor="member_b",
        audit_log=audit_log,
    )

    print(f"\nEPFL zone saved successfully: {saved_path}")

    # 7. Verify audit log
    valid, message = audit_log.verify()

    print(f"Audit verification: {valid}")
    print(f"Audit message: {message}")


if __name__ == "__main__":
    main()
