"""Disk budget for one training session.

Research records stay. A completed run keeps a single resume checkpoint only
until a confirmed persistent copy exists. Cleanup can be rehearsed without
deleting anything.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
MIN_FREE_BYTES = 4 * GIB
TARGET_BYTES = 8 * GIB

RESEARCH_NAMES = {
    "metrics.json",
    "history.csv",
    "config.json",
    "class_weights.json",
    "decisions.json",
    "gpu_benchmark.json",
    "stability_events.json",
    "manifest.json",
}
PROTECTED_ROOTS = ("artifacts/metrics", "artifacts/predictions", "artifacts/recovered", "data/splits")


class StorageError(RuntimeError):
    """Raised when a new experiment would start without enough free space."""


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class StorageManager:
    def __init__(
        self,
        out_root: Path,
        min_free_bytes: int = MIN_FREE_BYTES,
        target_bytes: int = TARGET_BYTES,
    ) -> None:
        self.out_root = Path(out_root)
        self.min_free_bytes = int(min_free_bytes)
        self.target_bytes = int(target_bytes)
        self.log_path = self.out_root / "artifacts" / "metrics" / "deletion_log.jsonl"

    def free_bytes(self, path: Path | None = None) -> int:
        target = path or self.out_root
        target.mkdir(parents=True, exist_ok=True)
        return int(shutil.disk_usage(target).free)

    def tree_bytes(self) -> int:
        total = 0
        if not self.out_root.exists():
            return 0
        for path in self.out_root.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        return total

    def classify(self, path: Path) -> str:
        relative = self._relative(path)
        name = path.name
        if name.endswith(".tmp") or name.endswith(".zip.tmp") or name == "__pycache__":
            return "temporary"
        if name == "last.pt":
            return "resume"
        if name == "best.pt":
            return "best"
        if name.endswith(".zip"):
            return "temporary"
        if relative.startswith(PROTECTED_ROOTS) or name in RESEARCH_NAMES or path.suffix == ".csv":
            return "research"
        return "other"

    def measure(self) -> dict[str, int]:
        sizes = {"research": 0, "resume": 0, "best": 0, "temporary": 0, "other": 0}
        if not self.out_root.exists():
            sizes["free"] = self.free_bytes()
            return sizes
        for path in self.out_root.rglob("*"):
            if path.is_file():
                sizes[self.classify(path)] += path.stat().st_size
        sizes["free"] = self.free_bytes()
        sizes["tree"] = sum(sizes[key] for key in ("research", "resume", "best", "temporary", "other"))
        return sizes

    def atomic_write_bytes(self, path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)

    def cleanup(self, dry_run: bool = True) -> list[dict[str, Any]]:
        """Remove only expired resume checkpoints and duplicate archives.

        A resume checkpoint is expired when its metrics say the run completed
        and artifacts/persistence/acks/<run>.json records a confirmed copy.
        best.pt, metrics, predictions and recovered files are not deleted.
        """
        planned: list[dict[str, Any]] = []
        planned.extend(self._expired_resume_checkpoints())
        planned.extend(self._duplicate_archives())
        for item in planned:
            item["dry_run"] = dry_run
            item["time"] = _now()
            if dry_run:
                continue
            path = Path(item["path"])
            if path.is_file() and self._allowed_to_delete(path):
                path.unlink()
                item["deleted"] = True
            else:
                item["deleted"] = False
        if planned and not dry_run:
            self._append_log(planned)
        return planned

    def ensure_capacity(self, dry_run: bool = False) -> dict[str, Any]:
        before = self.free_bytes()
        removed = []
        if before < self.min_free_bytes or self.tree_bytes() > self.target_bytes:
            removed = self.cleanup(dry_run=dry_run)
        free = self.free_bytes()
        report = {"free_before": before, "free_after": free, "removed": removed, "tree_bytes": self.tree_bytes()}
        if free < self.min_free_bytes:
            raise StorageError(
                f"свободно {free / GIB:.2f} ГиБ, порог {self.min_free_bytes / GIB:.0f} ГиБ. "
                "Новый эксперимент не запущен."
            )
        return report

    def ack_path(self, run_name: str) -> Path:
        return self.out_root / "artifacts" / "persistence" / "acks" / f"{run_name}.json"

    def mark_persisted(self, run_name: str, digest: str, version: str) -> None:
        payload = {"run_name": run_name, "sha256": digest, "version": version, "time": _now()}
        self.atomic_write_bytes(self.ack_path(run_name), json.dumps(payload, ensure_ascii=False).encode())

    def _expired_resume_checkpoints(self) -> list[dict[str, Any]]:
        found = []
        checkpoint_root = self.out_root / "artifacts" / "checkpoints"
        if not checkpoint_root.exists():
            return found
        for path in checkpoint_root.glob("*/last.pt"):
            if not self._resume_is_expired(path):
                continue
            found.append({"path": str(path), "role": "resume", "bytes": path.stat().st_size, "reason": "completed and persisted"})
        return found

    def _resume_is_expired(self, last_path: Path) -> bool:
        metrics = last_path.parent / "metrics.json"
        if not metrics.is_file():
            metrics = self.out_root / "artifacts" / "metrics" / last_path.parent.name / "metrics.json"
        if not metrics.is_file():
            return False
        try:
            payload = json.loads(metrics.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        if payload.get("status") != "completed":
            return False
        ack = self.ack_path(last_path.parent.name)
        return ack.is_file()

    def _duplicate_archives(self) -> list[dict[str, Any]]:
        export_dir = self.out_root / "export"
        if not export_dir.exists():
            return []
        archives = [path for path in export_dir.glob("*.zip") if path.is_file()]
        temporary = [path for path in export_dir.glob("*.tmp") if path.is_file()]
        found = [{"path": str(path), "role": "temporary", "bytes": path.stat().st_size, "reason": "temporary archive"} for path in temporary]
        if len(archives) <= 1:
            return found
        archives.sort(key=lambda path: path.stat().st_mtime)
        for path in archives[:-1]:
            found.append({"path": str(path), "role": "temporary", "bytes": path.stat().st_size, "reason": "older duplicate archive"})
        return found

    def _allowed_to_delete(self, path: Path) -> bool:
        role = self.classify(path)
        if role == "research" or role == "best" or role == "other":
            return False
        if role == "resume":
            return self._resume_is_expired(path)
        return role == "temporary"

    def _relative(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.out_root.resolve()).as_posix()
        except ValueError:
            return path.name

    def _append_log(self, rows: list[dict[str, Any]]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
