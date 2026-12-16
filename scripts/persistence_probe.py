"""Upload a probe file to the existing private results dataset and check it.

The dataset id stays sergeysmirnov2311/plankton-research-results.
Old versions are not deleted.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.persistence import KagglePublisher, PersistenceManager


def main() -> int:
    manager = PersistenceManager(ROOT, KagglePublisher())
    state = manager.publish_and_verify(
        "Stage A research records and persistence probe",
        extra={"probe.txt": b"plankton-persistence-probe"},
    )
    print(state)
    return 0 if state.get("confirmed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
