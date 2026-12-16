"""Hooks that run around an experiment without changing the training step."""

from __future__ import annotations

import os
from pathlib import Path

from src.experiments import load_results, run_name
from src.storage import StorageManager


def persist_enabled() -> bool:
    return os.environ.get("PLANKTON_PERSIST") == "1"


def guard_disk(out_root: Path) -> None:
    StorageManager(out_root).ensure_capacity(dry_run=False)


def persist_records(out_root: Path, reason: str) -> bool:
    """Upload the research bundle. Local files are kept if confirmation fails."""
    if not persist_enabled():
        return True
    from src.persistence import KagglePublisher, PersistenceError, PersistenceManager

    manager = PersistenceManager(out_root, KagglePublisher())
    try:
        state = manager.publish_and_verify(reason)
    except PersistenceError as exc:
        print(f"постоянное сохранение не подтверждено: {exc}", flush=True)
        return False
    storage = StorageManager(out_root)
    version = str(state.get("version", ""))
    for row in load_results():
        if row.get("status") in {"completed", "skipped_duplicate"}:
            storage.mark_persisted(run_name(row), "bundle", version)
    storage.cleanup(dry_run=False)
    print(f"persistent save confirmed, dataset version {version}", flush=True)
    return True
