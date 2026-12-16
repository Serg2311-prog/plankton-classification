"""Tables built only from saved experiment records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULT_COLUMNS = [
    "stage",
    "experiment_id",
    "code_sha256",
    "data_sha256",
    "split_sha256",
    "architecture",
    "pretrained",
    "finetune_strategy",
    "preprocessing",
    "augmentation",
    "imbalance_strategy",
    "batch_size",
    "learning_rate",
    "seed",
    "fold",
    "eval_split",
    "amp",
    "precision",
    "trainable_parameters",
    "total_parameters",
    "best_epoch",
    "epochs_ran",
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "mcc",
    "roc_auc_ovr",
    "training_time_sec",
    "optimizer_steps",
    "status",
    "reused_from",
    "notes",
    "support",
]


def results_frame(rows: list[dict]) -> pd.DataFrame:
    flat = [{column: row.get(column) for column in RESULT_COLUMNS} for row in rows]
    return pd.DataFrame(flat)


def class_metrics_frame(rows: list[dict]) -> pd.DataFrame:
    records = []
    for row in rows:
        for item in row.get("per_class") or []:
            records.append(
                {
                    "experiment_id": row.get("experiment_id"),
                    "seed": row.get("seed"),
                    "fold": row.get("fold"),
                    "eval_split": row.get("eval_split"),
                    "status": row.get("status"),
                    **item,
                }
            )
    return pd.DataFrame(records)


def completed(frame: pd.DataFrame, eval_split: str = "cv_val") -> pd.DataFrame:
    """Rows that are themselves finished trainings.

    A skipped_duplicate cites another training. It belongs in a configuration
    table and does not belong in a count of independent trainings.
    """
    if frame.empty:
        return frame
    subset = frame[(frame["status"] == "completed") & (frame["eval_split"] == eval_split)].copy()
    return subset


def cited(frame: pd.DataFrame, eval_split: str = "cv_val") -> pd.DataFrame:
    """Configuration results, including a reused training cited under another id."""
    if frame.empty:
        return frame
    statuses = {"completed", "skipped_duplicate"}
    subset = frame[frame["status"].isin(statuses) & (frame["eval_split"] == eval_split)].copy()
    return subset


def aggregate(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if frame.empty:
        return frame
    metrics = [
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "macro_recall",
        "mcc",
        "training_time_sec",
    ]
    rows = []
    for keys, group in frame.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = dict(zip(group_cols, keys))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            record[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        record["n_runs"] = int(len(group))
        record["trainable_parameters"] = group["trainable_parameters"].iloc[0]
        rows.append(record)
    return pd.DataFrame(rows)


def write_tables(rows: list[dict], report_dir: Path) -> pd.DataFrame:
    report_dir.mkdir(parents=True, exist_ok=True)
    frame = results_frame(rows)
    frame.to_csv(report_dir / "experiment_results.csv", index=False)
    class_metrics_frame(rows).to_csv(report_dir / "class_metrics.csv", index=False)
    if "stage" in frame.columns:
        for stage, group in frame.groupby(frame["stage"].fillna("unspecified")):
            group.to_csv(report_dir / f"stage_{stage}_results.csv", index=False)
    dev = cited(frame, "cv_val")
    if dev.empty:
        return frame
    # Seed stays in the key so stability repeats are not averaged into the
    # configuration that was selected at seed 42.
    blocks = {
        "architectures": ["experiment_id", "seed", "architecture", "finetune_strategy", "pretrained"],
        "preprocessing": ["experiment_id", "seed", "preprocessing"],
        "augmentation": ["experiment_id", "seed", "augmentation"],
        "finetune": ["experiment_id", "seed", "finetune_strategy"],
        "imbalance": ["experiment_id", "seed", "imbalance_strategy"],
        "batch_size": ["experiment_id", "seed", "batch_size"],
    }
    for name, columns in blocks.items():
        present = [column for column in columns if column in dev.columns]
        aggregate(dev, present).to_csv(report_dir / f"summary_{name}.csv", index=False)
    return frame
