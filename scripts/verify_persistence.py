"""Download the current research dataset and compare checksums. Does not upload."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.persistence import KagglePublisher, PersistenceManager


def main() -> int:
    manager = PersistenceManager(ROOT, KagglePublisher())
    manifest = json.loads((ROOT / "artifacts" / "persistence" / "bundle" / "manifest.json").read_text(encoding="utf-8"))
    version = "5"
    manager._verify_sample(version, manifest)
    manager._write_state(
        {
            "confirmed": True,
            "version": version,
            "dataset": manager.dataset,
            "files": len(manifest["files"]),
        }
    )
    print({"confirmed": True, "version": version})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
