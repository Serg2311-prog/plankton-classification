"""Load original or recovered stage records without inventing missing runs."""

from __future__ import annotations

import hashlib
import json
import statistics
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

SUMMARY_COLUMNS = [
    "experiment",
    "n_folds",
    "accuracy_mean",
    "accuracy_std",
    "balanced_accuracy_mean",
    "balanced_accuracy_std",
    "macro_precision_mean",
    "macro_precision_std",
    "macro_recall_mean",
    "macro_recall_std",
    "macro_f1_mean",
    "macro_f1_std",
    "weighted_f1_mean",
    "weighted_f1_std",
    "status",
    "source",
]

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
]

TRAINING_FILES = [
    "src/training.py",
    "src/models.py",
    "src/data.py",
    "src/losses.py",
    "src/augmentations.py",
    "src/preprocessing.py",
    "src/evaluation.py",
]


def training_modules_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for relative in TRAINING_FILES:
        path = root / relative
        digest.update(relative.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def import_original_archive(archive: Path, out_root: Path, project_root: Path) -> dict[str, Any]:
    """Copy metrics, predictions and small checkpoint records. Weight files stay in the archive."""
    archive = Path(archive)
    out_root = Path(out_root)
    copied = []
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            name = info.filename
            if info.is_dir() or name.startswith("/") or ".." in Path(name).parts:
                continue
            if name.endswith(".pt") or name.endswith(".png"):
                continue
            if not name.startswith("artifacts/"):
                continue
            target = out_root / name
            if target.exists():
                copied.append(name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(handle.read(info))
            copied.append(name)
    rows = _completed_rows(out_root)
    summary = summarize_rows(rows, status="original_archive", source=archive.name)
    recovered = out_root / "artifacts" / "recovered"
    recovered.mkdir(parents=True, exist_ok=True)
    summary_path = recovered / "stage_A_summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    decisions_path = out_root / "artifacts" / "metrics" / "decisions.json"
    decisions = json.loads(decisions_path.read_text(encoding="utf-8")) if decisions_path.is_file() else {}
    code_hashes = sorted({row.get("code_sha256") for row in rows if row.get("code_sha256")})
    pin = {
        "accepted_code_sha256": code_hashes,
        "training_modules_sha256": training_modules_sha256(project_root),
        "training_files": {relative: _sha(project_root / relative) for relative in TRAINING_FILES},
        "note": (
            "Reuse of stage A stays valid while these training files keep the recorded hashes. "
            "fit_model now accepts an optional progress callback; it was not used when these runs were trained, "
            "and the optimizer, AMP overflow handling, clipping and early stopping are unchanged. "
            "A later edit of a listed file invalidates reuse."
        ),
    }
    (recovered / "reuse_pin.json").write_text(json.dumps(pin, indent=2), encoding="utf-8")
    provenance = {
        "stage_A": {
            "status": "original_archive",
            "archive": str(archive),
            "completed_runs": len(rows),
            "per_fold_metrics": True,
            "predictions": True,
            "weights": "present inside the archive as best.pt and last.pt; not extracted",
            "decisions": decisions,
        },
        "stage_B": {
            "status": "unconfirmed",
            "completed": False,
            "note": (
                "No stage B metrics, predictions or checkpoints were found locally or in "
                "sergeysmirnov2311/plankton-research-results version 1. "
                "A verbal report that training reached E09_fold1 is not a result."
            ),
        },
    }
    (recovered / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"copied": len(copied), "runs": len(rows), "summary": str(summary_path)}


def summarize_rows(rows: list[dict], status: str, source: str) -> list[dict[str, Any]]:
    order = ["E01", "E01b", "E02", "E23", "E03", "E04", "E05"]
    present = []
    for experiment in order:
        subset = [
            row
            for row in rows
            if row.get("experiment_id") == experiment
            and row.get("status") == "completed"
            and row.get("eval_split") == "cv_val"
        ]
        if not subset:
            continue
        record: dict[str, Any] = {
            "experiment": experiment,
            "n_folds": len(subset),
            "status": status,
            "source": source,
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in subset]
            record[f"{metric}_mean"] = statistics.mean(values)
            record[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        present.append(record)
    return present


def load_summary(out_root: Path) -> pd.DataFrame:
    path = Path(out_root) / "artifacts" / "recovered" / "stage_A_summary.csv"
    if not path.is_file():
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    return pd.read_csv(path)


def recovered_macro_f1(out_root: Path, experiment_id: str) -> float | None:
    """Use an aggregate only when it is explicitly marked recovered and per-fold rows are absent."""
    frame = load_summary(out_root)
    if frame.empty or "experiment" not in frame.columns:
        return None
    subset = frame[frame["experiment"] == experiment_id]
    if subset.empty:
        return None
    status = str(subset.iloc[0]["status"])
    if status != "recovered_from_actual_run_output":
        return None
    return float(subset.iloc[0]["macro_f1_mean"])


def write_recovered_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write an aggregate table. This does not create per-fold files or checkpoints."""
    frame = pd.DataFrame(rows)
    missing = [column for column in SUMMARY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"summary is missing columns: {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _completed_rows(out_root: Path) -> list[dict]:
    rows = []
    root = out_root / "artifacts" / "metrics"
    if not root.exists():
        return rows
    for path in sorted(root.glob("*/metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") == "completed" and payload.get("eval_split") == "cv_val":
            rows.append(payload)
    return rows


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
