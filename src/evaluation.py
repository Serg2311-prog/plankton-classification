"""Metrics computed on a full split, never as an average of batch scores."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))
    present = [int(c) for c in labels if np.any(y_true == c)]
    missing = [class_names[c] for c in labels if c not in present]
    per_class = []
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for index, name in enumerate(class_names):
        support = int(np.sum(y_true == index))
        per_class.append(
            {
                "class_name": name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": support,
            }
        )
    roc_auc = None
    if y_proba is not None and len(present) == len(labels) and len(y_true) > 0:
        try:
            roc_auc = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    labels=labels,
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError:
            roc_auc = None
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    outcomes = []
    for index, name in enumerate(class_names):
        support = int(np.sum(y_true == index))
        correct = int(matrix[index, index]) if support else 0
        outcomes.append(
            {
                "class_name": name,
                "support": support,
                "correct": correct,
                "incorrect": int(support - correct),
            }
        )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(y_true) else None,
        "roc_auc_ovr": roc_auc,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "missing_classes": missing,
        "support": int(len(y_true)),
        "class_outcomes": outcomes,
    }


def grouped_bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Cluster bootstrap over observation groups. Not a significance test."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < 2 or len(y_true) == 0:
        return {"low": None, "median": None, "high": None, "n_groups": int(len(unique))}
    labels = list(range(n_classes))
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=np.float64)
    grouped: dict[object, np.ndarray] = {
        group: np.flatnonzero(groups == group) for group in unique
    }
    for draw in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        indexes = np.concatenate([grouped[group] for group in chosen])
        scores[draw] = f1_score(
            y_true[indexes],
            y_pred[indexes],
            labels=labels,
            average="macro",
            zero_division=0,
        )
    low, median, high = np.percentile(scores, [2.5, 50, 97.5])
    return {
        "low": float(low),
        "median": float(median),
        "high": float(high),
        "n_groups": int(len(unique)),
    }


def align_probabilities(classes: np.ndarray, probabilities: np.ndarray, n_classes: int) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], n_classes), dtype=np.float64)
    for column, class_index in enumerate(classes):
        aligned[:, int(class_index)] = probabilities[:, column]
    return aligned
