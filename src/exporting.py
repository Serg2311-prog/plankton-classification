"""Zip metrics and checkpoints so a Kaggle session can be continued later.

Files in /kaggle/working disappear when an interactive session ends unless the
user downloads this archive or saves a notebook version. The next session
imports the archive before training.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.utils import write_json


def _safe_arcname(out_root: Path, path: Path) -> str | None:
    try:
        relative = path.resolve().relative_to(out_root.resolve())
    except ValueError:
        return None
    text = relative.as_posix()
    if text.startswith("../") or text.startswith("/"):
        return None
    return text


def export_results(out_root: Path) -> Path | None:
    """Refresh export/plankton_results.zip. Failures are recorded, not hidden."""
    try:
        destination = out_root / "export" / "plankton_results.zip"
        destination.parent.mkdir(parents=True, exist_ok=True)
        include_roots = [
            out_root / "reports",
            out_root / "artifacts" / "metrics",
            out_root / "artifacts" / "predictions",
            out_root / "artifacts" / "checkpoints",
            out_root / "data" / "splits",
        ]
        temporary = destination.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for root in include_roots:
                if not root.exists():
                    continue
                for path in root.rglob("*"):
                    if not path.is_file():
                        continue
                    if path.suffix == ".zip" or path.name.endswith(".zip.tmp"):
                        continue
                    # last.pt is kept on disk for the current session. The archive
                    # carries best.pt, history and metrics; interrupted runs still
                    # include last.pt so the next session can resume them.
                    if path.name == "last.pt":
                        metrics = path.parent / "metrics.json"
                        if metrics.exists() and '"status": "completed"' in metrics.read_text(encoding="utf-8"):
                            continue
                    arcname = _safe_arcname(out_root, path)
                    if arcname is None:
                        continue
                    archive.write(path, arcname)
        temporary.replace(destination)
        return destination
    except Exception as exc:
        write_json(out_root / "export" / "export_error.json", {"error": str(exc)})
        return None


def import_results(archive_path: Path, out_root: Path) -> int:
    """Copy missing result files from an earlier session. Existing files stay."""
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    copied = 0
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("/") or ".." in Path(name).parts:
                continue
            target = out_root / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
            copied += 1
    return copied
