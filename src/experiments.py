"""One experiment run: neural training or a sklearn baseline."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import make_loader, split_frame
from src.evaluation import align_probabilities, compute_metrics
from src.losses import build_criterion
from src.models import build_model, estimate_macs, parameter_summary
from src.reporting import write_tables
from src.training import TrainingDiverged, fit_model
from src.utils import (
    choose_device,
    default_num_workers,
    get_out_root,
    get_root,
    load_protocol,
    read_json,
    write_json,
)

IDENTITY_KEYS = [
    "architecture",
    "pretrained",
    "finetune_strategy",
    "preprocessing",
    "augmentation",
    "imbalance_strategy",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "max_epochs",
    "patience",
    "seed",
    "fold",
    "eval_split",
    "image_size",
    "protocol_sha256",
    "split_sha256",
    "code_sha256",
    "data_sha256",
    "focal_gamma",
    "amp",
]

FEATURE_COLUMNS = ["width", "height", "aspect_ratio", "brightness_mean", "contrast_std"]


def protocol_sha256() -> str:
    payload = json.dumps(load_protocol(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def code_sha256() -> str:
    """Hash of the training code. A mismatch blocks reuse of older results."""
    root = get_root()
    digest = hashlib.sha256()
    paths = sorted((root / "src").rglob("*.py")) + sorted((root / "scripts").rglob("*.py"))
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def data_sha256(manifest: pd.DataFrame) -> str:
    """Hash of per-image pixel digests. A changed file cannot reuse old metrics."""
    column = "pixel_sha256" if "pixel_sha256" in manifest.columns else "image_id"
    payload = "\n".join(manifest.sort_values("image_id")[column].astype(str))
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes())
    return digest.hexdigest()[:12]


def run_name(config: dict[str, Any]) -> str:
    return (
        f"{config['experiment_id']}_fold{config['fold']}_seed{config['seed']}_{config['eval_split']}_{'amp' if config.get('amp') else 'fp32'}"
    )


def identity(config: dict[str, Any]) -> tuple:
    return tuple(config.get(key) for key in IDENTITY_KEYS)


def load_results(metrics_root: Path | None = None) -> list[dict]:
    root = metrics_root or (get_out_root() / "artifacts" / "metrics")
    rows = []
    if not root.exists():
        return rows
    for path in sorted(root.glob("*/metrics.json")):
        rows.append(read_json(path))
    return rows


def _store(result: dict[str, Any]) -> dict[str, Any]:
    metrics_dir = get_out_root() / "artifacts" / "metrics" / run_name(result)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_dir / "metrics.json", result)
    out_root = get_out_root()
    write_tables(load_results(), out_root / "reports")
    from src.exporting import export_results

    export_results(out_root)
    return result


def find_reusable(
    config: dict[str, Any],
    rows: list[dict] | None = None,
    require_artifacts: bool = False,
) -> dict | None:
    """Reuse only a completed run whose code, data and split hashes match.

    The experiment id is not part of the key: the same configuration may be
    cited under another id. A missing or different hash never matches, unless
    artifacts/recovered/reuse_pin.json explicitly accepts the stored code hash
    and the current training-module hash still matches that pin.
    """
    required = ("code_sha256", "data_sha256", "split_sha256", "protocol_sha256")
    if any(config.get(key) is None for key in required):
        return None
    target = identity(config)
    for row in rows if rows is not None else load_results():
        if row.get("status") != "completed":
            continue
        if any(row.get(key) is None for key in required):
            continue
        matched = identity(row) == target or _pin_allows(config, row)
        if not matched:
            continue
        if require_artifacts and not _prediction_exists(row):
            continue
        return row
    return None


def _pin_allows(config: dict[str, Any], row: dict[str, Any]) -> bool:
    pin_path = get_out_root() / "artifacts" / "recovered" / "reuse_pin.json"
    if not pin_path.is_file():
        return False
    pin = read_json(pin_path)
    if row.get("code_sha256") not in set(pin.get("accepted_code_sha256") or []):
        return False
    from src.recovered import training_modules_sha256

    if training_modules_sha256(get_root()) != pin.get("training_modules_sha256"):
        return False
    for key in IDENTITY_KEYS:
        if key == "code_sha256":
            continue
        if config.get(key) != row.get(key):
            return False
    return True


def _prediction_exists(row: dict[str, Any]) -> bool:
    path = get_out_root() / "artifacts" / "predictions" / f"{run_name(row)}.csv"
    return path.is_file()


def _frames(assignments: pd.DataFrame, fold: int, eval_split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if eval_split == "cv_val":
        return split_frame(assignments, fold, "train_dev"), split_frame(assignments, fold, "val_dev")
    if eval_split == "confirmation":
        return split_frame(assignments, fold, "train_final"), split_frame(assignments, fold, "confirmation")
    raise KeyError(eval_split)


def _base_result(config: dict[str, Any], metrics: dict, started: float, notes: str = "") -> dict[str, Any]:
    return {
        **config,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "mcc": metrics["mcc"],
        "roc_auc_ovr": metrics["roc_auc_ovr"],
        "training_time_sec": time.perf_counter() - started,
        "optimizer_steps": 0,
        "best_epoch": None,
        "epochs_ran": 0,
        "status": "completed",
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "missing_classes": metrics["missing_classes"],
        "support": metrics["support"],
        "reused_from": None,
        "notes": notes,
    }


def run_sklearn(
    config: dict[str, Any],
    assignments: pd.DataFrame,
    class_names: list[str],
) -> dict[str, Any]:
    existing = find_reusable(config)
    if existing is not None and existing["experiment_id"] == config["experiment_id"]:
        return existing
    if existing is not None:
        copied = dict(existing)
        copied["experiment_id"] = config["experiment_id"]
        copied["stage"] = config.get("stage", existing.get("stage"))
        copied["reused_from"] = run_name(existing)
        copied["notes"] = f"повторно использован прогон {run_name(existing)}"
        _copy_predictions(existing, copied)
        return _store(copied)
    train_frame, val_frame = _frames(assignments, int(config["fold"]), config["eval_split"])
    y_train = train_frame["label"].to_numpy()
    y_val = val_frame["label"].to_numpy()
    started = time.perf_counter()
    if config["architecture"] == "dummy_most_frequent":
        model = DummyClassifier(strategy="most_frequent")
        model.fit(np.zeros((len(train_frame), 1)), y_train)
        raw = model.predict_proba(np.zeros((len(val_frame), 1)))
        trainable = 0
        notes = "Предсказывает наиболее частый класс обучающей части."
    elif config["architecture"] == "logreg_covariates":
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=int(config["seed"]),
                    ),
                ),
            ]
        )
        model.fit(train_frame[FEATURE_COLUMNS].to_numpy(dtype=float), y_train)
        raw = model.predict_proba(val_frame[FEATURE_COLUMNS].to_numpy(dtype=float))
        classifier = model.named_steps["clf"]
        trainable = int(classifier.coef_.size + classifier.intercept_.size)
        notes = (
            "Логистическая регрессия по ширине, высоте, соотношению сторон, "
            "средней яркости и СКО. Стандартизация только по train. "
            "class_weight='balanced'."
        )
    else:
        raise KeyError(config["architecture"])
    probabilities = align_probabilities(model.classes_ if config["architecture"] == "dummy_most_frequent" else model.named_steps["clf"].classes_, raw, len(class_names))
    predictions = probabilities.argmax(axis=1)
    metrics = compute_metrics(y_val, predictions, probabilities, class_names)
    result = _base_result(config, metrics, started, notes)
    result["trainable_parameters"] = trainable
    result["total_parameters"] = trainable
    prediction = pd.DataFrame(
        {
            "image_id": val_frame["image_id"].tolist(),
            "y_true": y_val.astype(int),
            "y_pred": predictions.astype(int),
        }
    )
    for index, name in enumerate(class_names):
        prediction[f"proba_{name}"] = probabilities[:, index]
    pred_path = get_out_root() / "artifacts" / "predictions" / f"{run_name(config)}.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(pred_path, index=False)
    return _store(result)


def _failed(config: dict[str, Any], message: str) -> dict[str, Any]:
    result = {
        **config,
        "status": "failed",
        "notes": message,
        "macro_f1": None,
        "accuracy": None,
        "balanced_accuracy": None,
        "macro_precision": None,
        "macro_recall": None,
        "weighted_f1": None,
        "mcc": None,
        "roc_auc_ovr": None,
        "per_class": [],
        "reused_from": None,
    }
    return _store(result)


def run_neural(
    config: dict[str, Any],
    assignments: pd.DataFrame,
    data_root: Path,
    class_names: list[str],
) -> dict[str, Any]:
    rows = load_results()
    existing = find_reusable(config, rows, require_artifacts=True)
    if existing is not None:
        if existing["experiment_id"] == config["experiment_id"] and run_name(existing) == run_name(config):
            return existing
        copied = dict(existing)
        copied["experiment_id"] = config["experiment_id"]
        copied["stage"] = config.get("stage", existing.get("stage"))
        copied["status"] = "skipped_duplicate"
        copied["reused_from"] = run_name(existing)
        copied["notes"] = f"конфигурация совпадает с {run_name(existing)}; повторное обучение не запускалось"
        _copy_predictions(existing, copied)
        return _store(copied)
    name = run_name(config)
    run_dir = get_out_root() / "artifacts" / "checkpoints" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    train_frame, val_frame = _frames(assignments, int(config["fold"]), config["eval_split"])
    y_train = train_frame["label"].to_numpy()
    criterion, sampler_weights, class_weight_values = build_criterion(
        config["imbalance_strategy"],
        y_train,
        len(class_names),
        focal_gamma=float(config["focal_gamma"]),
    )
    if class_weight_values is not None:
        write_json(run_dir / "class_weights.json", {"weights": class_weight_values.tolist(), "classes": class_names})
    device = choose_device()
    workers = int(config.get("num_workers", default_num_workers()))

    def factory(epoch: int):
        return make_loader(
            train_frame,
            data_root,
            int(config["image_size"]),
            config["preprocessing"],
            config["augmentation"],
            train=True,
            batch_size=int(config["batch_size"]),
            seed=int(config["seed"]) + int(epoch),
            sample_weights=sampler_weights,
            num_workers=workers,
        )

    train_eval_loader = make_loader(
        train_frame,
        data_root,
        int(config["image_size"]),
        config["preprocessing"],
        "A0",
        train=False,
        batch_size=int(config["batch_size"]),
        seed=int(config["seed"]),
        num_workers=workers,
    )
    val_loader = make_loader(
        val_frame,
        data_root,
        int(config["image_size"]),
        config["preprocessing"],
        "A0",
        train=False,
        batch_size=int(config["batch_size"]),
        seed=int(config["seed"]),
        num_workers=workers,
    )
    model = build_model(
        config["architecture"],
        len(class_names),
        pretrained=bool(config["pretrained"]),
        strategy=config["finetune_strategy"],
    )
    summary = parameter_summary(model)
    config = dict(config)
    config["prediction_path"] = str(get_out_root() / "artifacts" / "predictions" / f"{name}.csv")
    config["macs"] = estimate_macs(model, int(config["image_size"]))
    config["trainable_parameters_build"] = summary["trainable"]
    attempt = dict(config)
    attempt["on_epoch"] = lambda row, current=config: _report_epoch(current, row)
    try:
        result = fit_model(
            model,
            factory,
            train_eval_loader,
            val_loader,
            criterion,
            class_names,
            attempt,
            run_dir,
            device,
        )
    except TrainingDiverged as exc:
        last = run_dir / "last.pt"
        if last.exists():
            last.unlink()
        if bool(config.get("amp", True)) and device.type == "cuda":
            retry = dict(config)
            retry["amp"] = False
            retry["resume"] = False
            retry["on_epoch"] = lambda row, current=retry: _report_epoch(current, row)
            model = build_model(
                config["architecture"],
                len(class_names),
                pretrained=bool(config["pretrained"]),
                strategy=config["finetune_strategy"],
            )
            try:
                result = fit_model(
                    model,
                    factory,
                    train_eval_loader,
                    val_loader,
                    criterion,
                    class_names,
                    retry,
                    run_dir,
                    device,
                )
                result["notes"] = f"повтор без AMP после расходимости ({exc})"
            except TrainingDiverged as second:
                _release(model)
                return _failed(config, f"обучение разошлось и без AMP: {second}")
        else:
            _release(model)
            return _failed(config, f"обучение разошлось: {exc}")
    result["reused_from"] = None
    if not result.get("notes"):
        result["notes"] = ""
    _release(model)
    return _store(result)


def _copy_predictions(source: dict[str, Any], target: dict[str, Any]) -> None:
    src = get_out_root() / "artifacts" / "predictions" / f"{run_name(source)}.csv"
    dst = get_out_root() / "artifacts" / "predictions" / f"{run_name(target)}.csv"
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def _release(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _metrics_complete(row: dict[str, Any]) -> bool:
    """Macro F1 and every class recall are present and finite."""
    try:
        if not math.isfinite(float(row.get("macro_f1"))):
            return False
    except (TypeError, ValueError):
        return False
    per_class = row.get("per_class")
    if not isinstance(per_class, list) or not per_class:
        return False
    for item in per_class:
        if not isinstance(item, dict) or "class_name" not in item:
            return False
        try:
            if not math.isfinite(float(item.get("recall"))):
                return False
        except (TypeError, ValueError):
            return False
    return row.get("fold") is not None and row.get("eval_split") == "cv_val"


def _configuration_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in IDENTITY_KEYS)


def _reused_is_eligible(row: dict[str, Any], rows: list[dict]) -> bool:
    """A skipped_duplicate counts only when its completed source matches and metrics are whole."""
    source_name = row.get("reused_from")
    if not source_name:
        return False
    if not _metrics_complete(row):
        return False
    sources = []
    for candidate in rows:
        try:
            label = run_name(candidate)
        except (KeyError, TypeError):
            continue
        if label == source_name:
            sources.append(candidate)
    if len(sources) != 1:
        return False
    source = sources[0]
    if source.get("status") != "completed" or not _metrics_complete(source):
        return False
    return _configuration_matches(row, source)


def _counts_for_selection(row: dict[str, Any], rows: list[dict]) -> bool:
    if row.get("eval_split") != "cv_val":
        return False
    if row.get("status") == "completed":
        return _metrics_complete(row)
    if row.get("status") == "skipped_duplicate":
        return _reused_is_eligible(row, rows)
    return False


def mean_macro_f1(rows: list[dict], experiment_id: str) -> float:
    values = [
        float(row["macro_f1"])
        for row in rows
        if row.get("experiment_id") == experiment_id and _counts_for_selection(row, rows)
    ]
    if values:
        return float(np.mean(values))
    from src.recovered import recovered_macro_f1

    recovered = recovered_macro_f1(get_out_root(), experiment_id)
    if recovered is not None:
        return recovered
    return -1.0


def _report_epoch(config: dict[str, Any], row: dict[str, Any]) -> None:
    print(
        " ".join(
            [
                f"stage={config.get('stage')}",
                f"experiment={config.get('experiment_id')}",
                f"fold={config.get('fold')}",
                f"epoch={int(row['epoch']) + 1}/{config.get('max_epochs')}",
                f"macro_f1={row.get('val_macro_f1')}",
                f"epoch_seconds={row.get('epoch_seconds')}",
            ]
        ),
        flush=True,
    )


def minority_recall(rows: list[dict], experiment_id: str, majority: str) -> float:
    values = []
    for row in rows:
        if row.get("experiment_id") != experiment_id or not _counts_for_selection(row, rows):
            continue
        for item in row.get("per_class") or []:
            if item["class_name"] != majority:
                values.append(float(item["recall"]))
    if not values:
        return -1.0
    return float(np.mean(values))


def choose_experiment(
    rows: list[dict],
    experiment_ids: list[str],
    majority: str,
    prefer: str | None = None,
) -> str:
    """Pick the best id by mean Macro F1, then minority recall.

    A complete tie keeps ``prefer`` when that id is one of the tied results.
    ``prefer`` does not override a strictly better score.
    """

    def key(experiment_id: str) -> tuple[float, float]:
        return (mean_macro_f1(rows, experiment_id), minority_recall(rows, experiment_id, majority))

    ranking = [(key(experiment_id), experiment_id) for experiment_id in experiment_ids]
    best_key = max(item[0] for item in ranking)
    tied = [experiment_id for score, experiment_id in ranking if score == best_key]
    if prefer is not None and prefer in tied and best_key[0] >= 0:
        return prefer
    return tied[0]


def skipped(config: dict[str, Any], reason: str) -> dict[str, Any]:
    result = {
        **config,
        "status": "skipped",
        "notes": reason,
        "macro_f1": None,
        "accuracy": None,
        "balanced_accuracy": None,
        "macro_precision": None,
        "macro_recall": None,
        "weighted_f1": None,
        "mcc": None,
        "roc_auc_ovr": None,
        "per_class": [],
        "reused_from": None,
        "fold": None,
        "seed": None,
    }
    metrics_dir = get_out_root() / "artifacts" / "metrics" / f"{config['experiment_id']}_skipped"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    write_json(metrics_dir / "metrics.json", result)
    write_tables(load_results(), get_out_root() / "reports")
    return result
