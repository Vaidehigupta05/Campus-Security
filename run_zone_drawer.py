
from pathlib import Path

import cv2

from src.ui.zone_drawer import (
    draw_zone_interactive,
    save_zone_config,
)
from src.security.audit_log import TamperEvidentAuditLog


def main():
    # 1. Load sample image
    image_path = Path("samples/bus.jpg")

    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found: {image_path}")

    frame = cv2.imread(str(image_path))

    if frame is None:
        raise ValueError("Could not read sample image")

    frame_height, frame_width = frame.shape[:2]

    print(f"Image loaded: {frame_width} x {frame_height}")

    # 2. Calculate a preview size while preserving aspect ratio
    max_width = 1000
    max_height = 700

    scale = min(
        max_width / frame_width,
        max_height / frame_height,
        1.0,
    )

    preview_width = max(1, int(frame_width * scale))
    preview_height = max(1, int(frame_height * scale))

    # 3. Open interactive polygon drawer
    print("\nDraw your restricted zone:")
    print("Left click : Add vertex")
    print("U          : Undo")
    print("R          : Reset")
    print("Enter      : Finish")
    print("Esc        : Cancel")

    points = draw_zone_interactive(
        frame,
        window_name="Campus Security - Zone Drawer",
        preview_size=(preview_width, preview_height),
    )

    if not points:
        print("\nDrawing cancelled or no valid polygon returned.")
        return

    # 4. Display final coordinates
    print("\nFinal polygon coordinates:")

    for index, (x, y) in enumerate(points, start=1):
        print(f"Point {index}: ({x:.2f}, {y:.2f})")

    # 5. Save zone configuration
    storage_dir = Path("storage/zones")
    audit_log = TamperEvidentAuditLog("storage/audit.jsonl")

    saved_path = save_zone_config(
        storage_dir=storage_dir,
        zone_name="BusSampleZone",
        points=points,
        frame_size=(frame_width, frame_height),
        actor="member_b",
        audit_log=audit_log,
    )

    print(f"\nZone saved successfully: {saved_path}")

    # 6. Verify audit log
    valid, message = audit_log.verify()

    print(f"Audit verification: {valid}")
    print(f"Audit message: {message}")


if __name__ == "__main__":
    main()
