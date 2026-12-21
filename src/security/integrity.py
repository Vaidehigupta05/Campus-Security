from pathlib import Path
import hashlib
import json


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(file_path: str | Path, expected_hex: str) -> None:
    expected = expected_hex.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("expected_hex must be a 64-character SHA-256 hex digest")

    actual = compute_sha256(file_path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}"
        )


def load_manifest(manifest_path: str | Path) -> dict[str, str]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Manifest must be a JSON object mapping relative paths to SHA-256 hashes")
    return {str(k): str(v).lower() for k, v in data.items()}
