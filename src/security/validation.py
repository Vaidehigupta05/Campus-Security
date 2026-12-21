from pathlib import Path
import math
import re

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_identifier(value: str, field_name: str = "id") -> str:
    if not isinstance(value, str) or not _SAFE_NAME_RE.match(value):
        raise ValueError(f"Invalid {field_name}: must match [A-Za-z0-9_-] (1..64 chars)")
    return value


def resolve_safe_snapshot_path(base_dir: str | Path, filename: str) -> Path:
    root = Path(base_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    candidate_name = Path(filename).name
    if candidate_name != filename or candidate_name in ("", ".", ".."):
        raise ValueError(f"Unsafe snapshot filename: {filename}")

    target = (root / candidate_name).resolve()
    if root not in target.parents:
        raise ValueError(f"Snapshot path escapes base directory: {target}")
    return target


def clamp_polygon_to_frame(
    points: list[tuple[float, float]],
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    if width <= 0 or height <= 0:
        raise ValueError("Frame width and height must be positive")
    if len(points) < 3:
        raise ValueError("Polygon requires at least 3 vertices")

    clamped: list[tuple[float, float]] = []
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Polygon coordinates must be finite")
        cx = min(max(float(x), 0.0), float(width - 1))
        cy = min(max(float(y), 0.0), float(height - 1))
        clamped.append((cx, cy))
    return clamped
