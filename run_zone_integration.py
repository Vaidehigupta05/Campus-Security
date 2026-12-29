
import json
from pathlib import Path

from src.analytics.engine import CampusIntrusionEngine
from src.analytics.config import AnalyticsConfig


def main():
    # 1. Load saved zone configuration
    zone_path = Path("storage/zones/zone_BusSampleZone.json")

    if not zone_path.exists():
        raise FileNotFoundError(
            f"Zone configuration not found: {zone_path}"
        )

    payload = json.loads(
        zone_path.read_text(encoding="utf-8")
    )

    zone_name = payload["zone_name"]
    frame_width = int(payload["frame_width"])
    frame_height = int(payload["frame_height"])

    points = [
        (float(x), float(y))
        for x, y in payload["points"]
    ]

    print(f"Loaded zone: {zone_name}")
    print(f"Frame dimensions: {frame_width} x {frame_height}")
    print(f"Number of vertices: {len(points)}")

    # 2. Initialize analytics engine
    config = AnalyticsConfig()

    engine = CampusIntrusionEngine(config)

    # 3. Set the saved polygon
    engine.set_zone(
        points,
        zone_name=zone_name,
    )

    # 4. Verify engine configuration
    assert engine.config.zone_name == zone_name
    assert engine.config.zone_points == points
    assert engine.evaluator.polygon is not None

    print("\nZone integration successful!")
    print(f"Active zone: {engine.config.zone_name}")
    print(f"Active polygon: {list(engine.evaluator.polygon.exterior.coords)}")

    # 5. Verify polygon bounds
    min_x, min_y, max_x, max_y = engine.evaluator.polygon.bounds

    print("\nPolygon boundaries:")
    print(f"Minimum X: {min_x}")
    print(f"Minimum Y: {min_y}")
    print(f"Maximum X: {max_x}")
    print(f"Maximum Y: {max_y}")

    # 6. Confirm audit log remains valid
    from src.security.audit_log import TamperEvidentAuditLog

    audit_log = TamperEvidentAuditLog("storage/audit.jsonl")
    valid, message = audit_log.verify()

    print(f"\nAudit verification: {valid}")
    print(f"Audit message: {message}")


if __name__ == "__main__":
    main()
