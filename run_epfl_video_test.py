
import json
from pathlib import Path

import cv2

from src.analytics.config import AnalyticsConfig
from src.analytics.engine import CampusIntrusionEngine
from src.alerts.pipeline import AlertPipeline
from src.security.audit_log import TamperEvidentAuditLog


VIDEO_PATH = Path("samples/campus_security_test.avi")
ZONE_PATH = Path("storage/zones/zone_EPFLCampusZone.json")
OUTPUT_PATH = Path("samples/epfl_annotated_output.mp4")

DB_PATH = Path("storage/alerts.db")
SNAPSHOT_DIR = Path("storage/snapshots")
AUDIT_PATH = Path("storage/audit.jsonl")


def main():
    # --------------------------------------------------
    # 1. Validate input files
    # --------------------------------------------------

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not ZONE_PATH.exists():
        raise FileNotFoundError(f"Zone configuration not found: {ZONE_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load saved EPFL zone
    # --------------------------------------------------

    with ZONE_PATH.open("r", encoding="utf-8") as file:
        zone_data = json.load(file)

    required_zone_fields = (
        "zone_name",
        "frame_width",
        "frame_height",
        "points",
    )

    if not all(field in zone_data for field in required_zone_fields):
        raise ValueError("EPFL zone configuration is incomplete")

    # --------------------------------------------------
    # 3. Open campus video
    # --------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open EPFL campus video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video properties")

    if (
        width != zone_data["frame_width"]
        or height != zone_data["frame_height"]
    ):
        cap.release()
        raise ValueError(
            "Video dimensions do not match saved EPFL zone dimensions"
        )

    # --------------------------------------------------
    # 4. Initialise analytics engine
    # --------------------------------------------------

    config = AnalyticsConfig(
        conf_thresh=0.25,
        intrusion_confirm_frames=3,
        trail_length=45,
    )

    engine = CampusIntrusionEngine(config)

    engine.set_zone(
        points=[
            tuple(point)
            for point in zone_data["points"]
        ],
        zone_name=zone_data["zone_name"],
    )

    # --------------------------------------------------
    # 5. Initialise audit log and alert pipeline
    # --------------------------------------------------

    audit_log = TamperEvidentAuditLog(AUDIT_PATH)

    alert_pipeline = AlertPipeline(
        db_path=DB_PATH,
        snapshot_dir=SNAPSHOT_DIR,
        cooldown_seconds=10,
        audit_log=audit_log,
        snapshot_retention_days=30,
    )

    # --------------------------------------------------
    # 6. Initialise annotated video writer
    # --------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated output video")

    # --------------------------------------------------
    # 7. Processing statistics
    # --------------------------------------------------

    frame_count = 0
    total_events = 0
    saved_alert_count = 0
    unique_event_track_ids = set()

    print("\nStarting EPFL end-to-end security analysis...")
    print(f"Video: {VIDEO_PATH}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps}")
    print(f"Expected frames: {expected_frames}")
    print(f"Zone: {zone_data['zone_name']}")

    # --------------------------------------------------
    # 8. Process video frame by frame
    # --------------------------------------------------

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            annotated_frame, events = engine.process_frame(frame)

            frame_count += 1
            total_events += len(events)

            if events:
                unique_event_track_ids.update(
                    event["track_id"] for event in events
                )

                # Send actual behavioural events to AlertPipeline.
                saved_alerts = alert_pipeline.process_events(
                    events,
                    frame=frame,
                    actor="member_b",
                )

                saved_alert_count += len(saved_alerts)

            # Save annotated frame.
            writer.write(annotated_frame)

            # Display live processing.
            cv2.imshow(
                "Campus Security - EPFL Monitoring",
                annotated_frame,
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nProcessing stopped by user.")
                break

            if frame_count % 100 == 0:
                print(
                    f"Processed: {frame_count} frames | "
                    f"Events: {total_events} | "
                    f"Saved alerts: {saved_alert_count}"
                )

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    # --------------------------------------------------
    # 9. Verify database records
    # --------------------------------------------------

    stored_alerts = alert_pipeline.get_alerts(limit=10)

    # --------------------------------------------------
    # 10. Verify audit log
    # --------------------------------------------------

    audit_valid, audit_message = audit_log.verify()

    # --------------------------------------------------
    # 11. Final report
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("EPFL END-TO-END SECURITY ANALYSIS REPORT")
    print("=" * 55)

    print(f"Expected video frames: {expected_frames}")
    print(f"Frames processed: {frame_count}")
    print(f"Frames not processed: {max(0, expected_frames - frame_count)}")

    if frame_count < expected_frames:
        print(
            "WARNING: Video processing ended before the reported "
            "frame count. Check the video decoder or processing termination."
        )

    print(f"\nTotal behavioural event occurrences: {total_events}")
    print(
        "Unique tracking IDs in generated events: "
        f"{sorted(unique_event_track_ids)}"
    )

    print(f"\nAlerts persisted in this run: {saved_alert_count}")
    print(f"Recent database alerts retrieved: {len(stored_alerts)}")

    print(f"\nDatabase location: {DB_PATH}")
    print(f"Snapshot directory: {SNAPSHOT_DIR}")
    print(f"Annotated video: {OUTPUT_PATH}")

    print(f"\nAudit verification: {audit_valid}")
    print(f"Audit message: {audit_message}")

    if not audit_valid:
        print("WARNING: Audit verification failed. Investigate the audit log.")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
