from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
from typing import Any


GENESIS_HASH = "0" * 64


def _canonical_hash(record_without_hash: dict[str, Any]) -> str:
    encoded = json.dumps(record_without_hash, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


class TamperEvidentAuditLog:
    def __init__(self, log_path: str | Path) -> None:
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._read_tail_hash()

    def _read_tail_hash(self) -> str:
        if not self.path.exists():
            return GENESIS_HASH
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            return GENESIS_HASH
        last = json.loads(lines[-1])
        return str(last["entry_hash"])

    def append(self, actor: str, action: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "actor": actor,
            "action": action,
            "details": details or {},
            "prev_hash": self._last_hash,
        }
        entry["entry_hash"] = _canonical_hash(entry)

        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

        self._last_hash = entry["entry_hash"]
        return entry

    def verify(self) -> tuple[bool, str]:
        if not self.path.exists():
            return True, "empty_log_ok"

        expected_prev = GENESIS_HASH
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

        for idx, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                return False, f"line {idx}: invalid JSON ({exc})"

            entry_hash = entry.get("entry_hash")
            prev_hash = entry.get("prev_hash")
            if prev_hash != expected_prev:
                return False, f"line {idx}: broken prev_hash chain"

            body = {k: v for k, v in entry.items() if k != "entry_hash"}
            computed = _canonical_hash(body)
            if computed != entry_hash:
                return False, f"line {idx}: payload hash mismatch"

            expected_prev = str(entry_hash)

        return True, f"verified_{len(lines)}_entries"
