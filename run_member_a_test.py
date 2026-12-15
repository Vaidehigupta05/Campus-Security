from pathlib import Path
import sys
import time as pytime
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.config import AnalyticsConfig
from src.analytics.engine import CampusIntrusionEngine


def main():
    video_path = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / "data" / "sample.mp4")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    cfg = AnalyticsConfig(
        model_path="yolov8n.pt",
        loiter_seconds=5.0,
        run_px_per_sec=250.0,
    )
    engine = CampusIntrusionEngine(cfg)

    prev_t = pytime.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        annotated, events = engine.process_frame(frame)
        curr_t = pytime.time()
        fps = 1.0 / max(curr_t - prev_t, 1e-5)
        prev_t = curr_t

        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )

        if events:
            print("EVENTS:", events)

        cv2.imshow("Member A - Campus Intrusion Engine", annotated)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()