"""Restore confirmed records and choose the next experiment that still needs work."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from src.persistence import sha256_file

STATUSES = (
    "pending",
    "running",
    "completed",
    "failed",
    "interrupted",
    "recovered",
    "skipped_duplicate",
)


class ResumeError(RuntimeError):
    pass


class ResumeManager:
    def __init__(self, out_root: Path) -> None:
        self.out_root = Path(out_root)

    def inspect(self) -> list[dict[str, Any]]:
        metrics_root = self.out_root / "artifacts" / "metrics"
        rows = []
        if not metrics_root.exists():
            return rows
        for path in sorted(metrics_root.glob("*/metrics.json")):
            rows.append(self._one(path))
        return rows

    def verify_manifest(self, manifest_path: Path) -> dict[str, Any]:
        if not manifest_path.is_file():
            raise ResumeError(f"manifest is missing: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ResumeError("manifest is unreadable") from exc
        mismatched = []
        for item in manifest.get("files") or []:
            path = self.out_root / item["path"]
            if item["path"] == "manifest.json":
                continue
            if not path.is_file():
                mismatched.append({"path": item["path"], "reason": "missing"})
                continue
            digest = sha256_file(path)
            if digest != item.get("sha256"):
                mismatched.append({"path": item["path"], "reason": "checksum"})
        return {"ok": not mismatched, "mismatched": mismatched, "files": len(manifest.get("files") or [])}

    def restore_tree(self, source: Path) -> dict[str, Any]:
        """Copy confirmed files from a dataset snapshot. Checksum failures are not imported."""
        source = Path(source)
        manifest_path = source / "manifest.json"
        if not manifest_path.is_file():
            return {"restored": 0, "reason": "manifest is missing"}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ResumeError("manifest is unreadable") from exc
        restored = 0
        mismatched = []
        for item in manifest.get("files") or []:
            if item.get("path") in {None, "manifest.json"}:
                continue
            origin = source / item["path"]
            if not origin.is_file() or sha256_file(origin) != item.get("sha256"):
                mismatched.append(item.get("path"))
                continue
            destination = self.out_root / item["path"]
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, destination)
            restored += 1
        if mismatched:
            raise ResumeError("backup checksum mismatch: " + ", ".join(str(item) for item in mismatched[:8]))
        archive = source / "records.zip"
        extracted = 0
        if archive.is_file():
            extracted = self._extract_records(archive)
        else:
            extracted = self._copy_unpacked(source, manifest.get("members") or [])
        return {"restored": restored, "extracted": extracted}

    def _copy_unpacked(self, source: Path, members: list[dict[str, Any]]) -> int:
        copied = 0
        for item in members:
            relative = item.get("path")
            if not relative:
                continue
            origin = source / "records" / relative
            if not origin.is_file():
                origin = source / relative
            if not origin.is_file() or sha256_file(origin) != item.get("sha256"):
                raise ResumeError(f"unpacked backup mismatch: {relative}")
            destination = self.out_root / relative
            if destination.exists():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, destination)
            copied += 1
        return copied

    def _extract_records(self, archive: Path) -> int:
        extracted = 0
        with zipfile.ZipFile(archive) as handle:
            for info in handle.infolist():
                name = info.filename
                if info.is_dir() or name.startswith("/") or ".." in Path(name).parts:
                    continue
                destination = self.out_root / name
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(handle.read(info))
                extracted += 1
        return extracted

    def next_pending(self, planned: list[dict[str, Any]]) -> dict[str, Any] | None:
        done = set()
        for row in self.inspect():
            if row["status"] in {"completed", "skipped_duplicate"}:
                done.add((row.get("experiment_id"), row.get("fold"), row.get("seed"), row.get("eval_split")))
        for item in planned:
            key = (item.get("experiment_id"), item.get("fold"), item.get("seed"), item.get("eval_split"))
            if key not in done:
                return item
        return None

    def _one(self, path: Path) -> dict[str, Any]:
        run_name = path.parent.name
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"run_name": run_name, "status": "failed", "reason": "metrics json is unreadable"}
        status = str(payload.get("status") or "pending")
        prediction = self.out_root / "artifacts" / "predictions" / f"{run_name}.csv"
        last = self.out_root / "artifacts" / "checkpoints" / run_name / "last.pt"
        if status not in STATUSES:
            status = "failed"
        if status == "completed" and not prediction.is_file():
            status = "interrupted"
        elif status == "running" and last.is_file():
            status = "interrupted"
        return {
            "run_name": run_name,
            "status": status,
            "experiment_id": payload.get("experiment_id"),
            "fold": payload.get("fold"),
            "seed": payload.get("seed"),
            "eval_split": payload.get("eval_split"),
            "macro_f1": payload.get("macro_f1"),
            "predictions": prediction.is_file(),
            "resume_checkpoint": last.is_file(),
        }
