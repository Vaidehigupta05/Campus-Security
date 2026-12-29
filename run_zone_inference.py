
import json
from pathlib import Path

import cv2

from src.analytics.config import AnalyticsConfig
from src.analytics.engine import CampusIntrusionEngine
from src.alerts.pipeline import AlertPipeline
from src.security.audit_log import TamperEvidentAuditLog


def main():

    # ==========================================
    # 1. LOAD SAMPLE IMAGE
    # ==========================================

    image_path = Path("samples/bus.jpg")
    frame = cv2.imread(str(image_path))

    if frame is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    height, width = frame.shape[:2]

    print(f"Image loaded: {width} x {height}")


    # ==========================================
    # 2. LOAD SAVED RESTRICTED ZONE
    # ==========================================

    zone_path = Path(
        "storage/zones/zone_BusSampleZone.json"
    )

    if not zone_path.exists():
        raise FileNotFoundError(
            f"Zone configuration not found: {zone_path}"
        )

    payload = json.loads(
        zone_path.read_text(encoding="utf-8")
    )

    if (
        payload["frame_width"] != width
        or payload["frame_height"] != height
    ):
        raise ValueError(
            "Zone dimensions do not match image dimensions"
        )

    points = [
        (float(x), float(y))
        for x, y in payload["points"]
    ]

    zone_name = payload["zone_name"]

    print(f"Loaded zone: {zone_name}")


    # ==========================================
    # 3. INITIALIZE YOLO ANALYTICS ENGINE
    # ==========================================

    config = AnalyticsConfig(
        model_path="yolov8n.pt"
    )

    engine = CampusIntrusionEngine(config)

    engine.set_zone(
        points,
        zone_name=zone_name
    )

    print("YOLO engine initialized successfully.")


    # ==========================================
    # 4. INITIALIZE AUDIT LOG
    # ==========================================

    audit_log = TamperEvidentAuditLog(
        "storage/audit.jsonl"
    )

    valid, message = audit_log.verify()

    if not valid:
        raise RuntimeError(
            f"Audit log verification failed: {message}"
        )

    print(f"Audit verification: {message}")


    # ==========================================
    # 5. INITIALIZE ALERT PIPELINE
    # ==========================================

    alert_pipeline = AlertPipeline(
        db_path="storage/alerts.db",
        snapshot_dir="storage/snapshots",
        cooldown_seconds=10,
        audit_log=audit_log,
    )

    print("Alert pipeline initialized successfully.")


    # ==========================================
    # 6. RUN YOLO INFERENCE
    # ==========================================

    print("\nRunning YOLO detection...")

    annotated_frame, events = engine.process_frame(
        frame
    )

    print("\nInference completed!")


    # ==========================================
    # 7. SAVE ANNOTATED OUTPUT
    # ==========================================

    output_dir = Path("outputs")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "zone_inference_result.jpg"
    )

    if not cv2.imwrite(
        str(output_path),
        annotated_frame
    ):
        raise RuntimeError(
            "Could not save annotated output"
        )

    print(f"Output saved: {output_path}")


    # ==========================================
    # 8. PROCESS ALERT EVENTS
    # ==========================================

    print(f"\nDetected events: {len(events)}")

    saved_alerts = alert_pipeline.process_events(
        events=events,
        frame=annotated_frame,
        actor="system",
    )

    print(
        f"New alerts stored: {len(saved_alerts)}"
    )

    for alert in saved_alerts:
        print("\nAlert stored:")
        print(f"ID: {alert['id']}")
        print(f"Type: {alert['alert_type']}")
        print(f"Track ID: {alert['track_id']}")
        print(f"Zone: {alert['zone_name']}")
        print(f"Snapshot: {alert['snapshot_path']}")


    # ==========================================
    # 9. DISPLAY STORED DATABASE ALERTS
    # ==========================================

    database_alerts = alert_pipeline.get_alerts(
        limit=10
    )

    print("\nRecent database alerts:")

    for alert in database_alerts:
        print(
            f"ID: {alert['id']} | "
            f"Type: {alert['alert_type']} | "
            f"Track: {alert['track_id']} | "
            f"Zone: {alert['zone_name']}"
        )


    # ==========================================
    # 10. VERIFY AUDIT LOG
    # ==========================================

    valid, message = audit_log.verify()

    print("\nFinal audit verification:", valid)
    print("Audit message:", message)

    if not valid:
        raise RuntimeError(
            f"Audit verification failed: {message}"
        )


    # ==========================================
    # 11. DISPLAY FINAL OUTPUT
    # ==========================================

    print("\nCampus Security inference pipeline completed!")

    cv2.imshow(
        "Campus Security - YOLO + Restricted Zone",
        annotated_frame
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
