"""Single training run with early stopping, checkpoints, and resume."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation import compute_metrics
from src.models import apply_train_mode, parameter_summary, trainable_parameters
from src.utils import capture_rng_state, restore_rng_state, seed_epoch, write_json


class TrainingDiverged(RuntimeError):
    """Raised when loss or gradients become non-finite. Values are not repaired."""


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        self.patience = int(patience)
        self.best: float | None = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if self.best is None or value > self.best:
            self.best = float(value)
            self.bad_epochs = 0
            self.should_stop = False
            return True
        self.bad_epochs += 1
        self.should_stop = self.bad_epochs >= self.patience
        return False

    def state_dict(self) -> dict[str, Any]:
        return {"best": self.best, "bad_epochs": self.bad_epochs, "patience": self.patience}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best = state["best"]
        self.bad_epochs = int(state["bad_epochs"])
        self.patience = int(state["patience"])
        self.should_stop = self.bad_epochs >= self.patience


def _move_batch(batch, device: torch.device):
    images, labels, image_ids = batch
    return images.to(device, non_blocking=True), labels.to(device, non_blocking=True), list(image_ids)


def set_learning_mode(model: nn.Module, architecture: str, strategy: str) -> None:
    if architecture == "resnet18" and strategy in {"feature_extraction", "partial"}:
        apply_train_mode(model, strategy)
    else:
        model.train()


def _tensor_bounds(tensor: torch.Tensor) -> tuple[float | None, float | None, bool]:
    value = tensor.detach().float()
    finite = bool(torch.isfinite(value).all().item())
    if value.numel() == 0 or not finite:
        return None, None, finite
    return float(value.min().item()), float(value.max().item()), True


def nonfinite_parameter_names(model: nn.Module) -> list[str]:
    """Names of trainable parameters whose unscaled gradients are NaN or Inf."""
    names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all().item()):
            names.append(name)
    return names


def _stability_event(
    epoch: int,
    batch_index: int,
    images: torch.Tensor,
    labels: torch.Tensor,
    logits: torch.Tensor,
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    names: list[str],
) -> dict[str, Any]:
    input_min, input_max, input_finite = _tensor_bounds(images)
    logits_min, logits_max, logits_finite = _tensor_bounds(logits)
    loss_value = loss.detach().float()
    counts = torch.bincount(labels.detach().cpu().long()).tolist()
    return {
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "class_counts": counts,
        "input_min": input_min,
        "input_max": input_max,
        "input_finite": input_finite,
        "logits_min": logits_min,
        "logits_max": logits_max,
        "logits_finite": logits_finite,
        "loss": float(loss_value.item()) if bool(torch.isfinite(loss_value).all().item()) else None,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "amp_scale": float(scaler.get_scale()) if use_amp else None,
        "use_amp": bool(use_amp),
        "nonfinite_parameters": names,
    }


def run_epoch_train(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    architecture: str,
    strategy: str,
    grad_clip: float,
    use_amp: bool,
    epoch: int = 0,
    events: list[dict[str, Any]] | None = None,
) -> tuple[float, int, int]:
    """Train one epoch.

    With AMP, non-finite gradients after unscale are an FP16 overflow. GradScaler
    skips that step and lowers its scale. The step is not clipped and the values
    are not replaced. Without AMP, the same gradients abort the run. An epoch
    that applies no optimizer step still aborts.
    """
    set_learning_mode(model, architecture, strategy)
    total_loss = 0.0
    seen = 0
    steps = 0
    overflows = 0
    parameters = trainable_parameters(model)
    for batch_index, batch in enumerate(loader):
        images, labels, _image_ids = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        loss_value = loss.detach().float()
        if loss_value.ndim != 0 or not bool(torch.isfinite(loss_value).all().item()):
            raise TrainingDiverged(f"non-finite loss: {loss_value}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        bad_names = nonfinite_parameter_names(model)
        if bad_names:
            event = _stability_event(
                epoch, batch_index, images, labels, logits, loss, optimizer, scaler, use_amp, bad_names
            )
            if events is not None:
                events.append(event)
            print("STABILITY", event, flush=True)
            if not use_amp:
                raise TrainingDiverged(
                    "non-finite gradients outside AMP: " + ", ".join(bad_names[:12])
                )
            # scaler.step sees the overflow recorded by unscale_ and does not
            # call optimizer.step. scaler.update lowers the scale afterwards.
            scaler.step(optimizer)
            scaler.update()
            overflows += 1
            continue
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch_size = int(labels.shape[0])
        total_loss += float(loss_value.item()) * batch_size
        seen += batch_size
        steps += 1
    if steps == 0 and overflows == 0:
        raise RuntimeError("Training loader produced no samples")
    if steps == 0:
        run_epoch_train.last_overflows = overflows
        raise TrainingDiverged(
            f"epoch {epoch}: all {overflows} optimizer steps were skipped after non-finite gradients"
        )
    run_epoch_train.last_overflows = overflows
    return total_loss / seen, steps, overflows


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    ce_loss = nn.CrossEntropyLoss()
    true_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    proba_parts: list[np.ndarray] = []
    id_parts: list[str] = []
    objective = 0.0
    plain = 0.0
    seen = 0
    for batch in loader:
        images, labels, image_ids = _move_batch(batch, device)
        logits = model(images)
        loss = criterion(logits, labels)
        plain_loss = ce_loss(logits, labels)
        probabilities = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probabilities, dim=1)
        batch_size = int(labels.shape[0])
        objective += float(loss.detach().item()) * batch_size
        plain += float(plain_loss.detach().item()) * batch_size
        seen += batch_size
        true_parts.append(labels.detach().cpu().numpy())
        pred_parts.append(predictions.detach().cpu().numpy())
        proba_parts.append(probabilities.detach().cpu().numpy())
        id_parts.extend(image_ids)
    if seen == 0:
        raise RuntimeError("Evaluation loader produced no samples")
    return {
        "y_true": np.concatenate(true_parts),
        "y_pred": np.concatenate(pred_parts),
        "y_proba": np.concatenate(proba_parts),
        "image_ids": id_parts,
        "objective_loss": objective / seen,
        "ce_loss": plain / seen,
    }


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Keep Adam moments on the same device as the parameters after resume."""
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _optimizer(model: nn.Module, learning_rate: float, weight_decay: float) -> torch.optim.Optimizer:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    if not groups:
        raise RuntimeError("No trainable parameters")
    return torch.optim.AdamW(groups, lr=learning_rate)


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _save_predictions(path: Path, prediction: dict[str, Any], class_names: list[str]) -> None:
    frame = pd.DataFrame(
        {
            "image_id": prediction["image_ids"],
            "y_true": prediction["y_true"].astype(int),
            "y_pred": prediction["y_pred"].astype(int),
        }
    )
    for index, name in enumerate(class_names):
        frame[f"proba_{name}"] = prediction["y_proba"][:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def fit_model(
    model: nn.Module,
    train_loader_factory,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    class_names: list[str],
    config: dict[str, Any],
    run_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Train until early stopping. Metrics in the result are from the best epoch."""
    run_dir.mkdir(parents=True, exist_ok=True)
    on_epoch = config.pop("on_epoch", None)
    write_json(run_dir / "config.json", config)
    use_amp = bool(config.get("amp", True) and device.type == "cuda")
    optimizer = _optimizer(model, float(config["learning_rate"]), float(config["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(config["scheduler_factor"]),
        patience=int(config["scheduler_patience"]),
        min_lr=float(config["min_lr"]),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stopper = EarlyStopping(int(config["patience"]))
    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_state = None
    best_epoch = None
    optimizer_steps = 0
    last_path = run_dir / "last.pt"
    if config.get("resume") and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        stopper.load_state_dict(checkpoint["early_stopping"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history = checkpoint.get("history", [])
        best_state = checkpoint.get("best_state")
        best_epoch = checkpoint.get("best_epoch")
        optimizer_steps = int(checkpoint.get("optimizer_steps", 0))
        if checkpoint.get("rng") is not None:
            restore_rng_state(checkpoint["rng"])
    criterion = criterion.to(device)
    model.to(device)
    _move_optimizer_state(optimizer, device)
    started = time.perf_counter()
    max_epochs = int(config["max_epochs"])
    stability_events: list[dict[str, Any]] = []
    for epoch in range(start_epoch, max_epochs):
        epoch_started = time.perf_counter()
        seed_epoch(int(config["seed"]), epoch)
        train_loader = train_loader_factory(epoch)
        try:
            train_loss, steps, overflows = run_epoch_train(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                config["architecture"],
                config["finetune_strategy"],
                float(config["grad_clip"]),
                use_amp,
                epoch=epoch,
                events=stability_events,
            )
        except TrainingDiverged:
            if stability_events:
                write_json(run_dir / "stability_events.json", stability_events)
            raise
        optimizer_steps += steps
        train_prediction = predict_loader(model, train_eval_loader, criterion, device)
        val_prediction = predict_loader(model, val_loader, criterion, device)
        train_metrics = compute_metrics(
            train_prediction["y_true"],
            train_prediction["y_pred"],
            train_prediction["y_proba"],
            class_names,
        )
        val_metrics = compute_metrics(
            val_prediction["y_true"],
            val_prediction["y_pred"],
            val_prediction["y_proba"],
            class_names,
        )
        if val_metrics["macro_f1"] is None or not np.isfinite(val_metrics["macro_f1"]):
            raise TrainingDiverged("validation Macro F1 is not finite")
        improved = stopper.step(float(val_metrics["macro_f1"]))
        if improved:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
        scheduler.step(float(val_metrics["macro_f1"]))
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_prediction["objective_loss"],
            "val_ce": val_prediction["ce_loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_macro_f1": val_metrics["macro_f1"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": time.perf_counter() - epoch_started,
            "optimizer_steps": optimizer_steps,
            "amp_overflow_steps": overflows,
            "amp": use_amp,
        }
        history.append(row)
        _write_history(run_dir / "history.csv", history)
        if on_epoch is not None:
            on_epoch(dict(row))
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_state": best_state,
            "early_stopping": stopper.state_dict(),
            "history": history,
            "optimizer_steps": optimizer_steps,
            "rng": capture_rng_state(),
            "config": config,
        }
        torch.save(checkpoint, last_path)
        if stopper.should_stop:
            break
    if best_state is None or best_epoch is None:
        raise RuntimeError("Training finished without a best checkpoint")
    model.load_state_dict(best_state)
    val_prediction = predict_loader(model, val_loader, criterion, device)
    metrics = compute_metrics(
        val_prediction["y_true"], val_prediction["y_pred"], val_prediction["y_proba"], class_names
    )
    torch.save(
        {
            "model": best_state,
            "epoch": best_epoch,
            "best_metric": metrics["macro_f1"],
            "config": config,
            "class_names": class_names,
        },
        run_dir / "best.pt",
    )
    prediction_path = Path(config["prediction_path"])
    _save_predictions(prediction_path, val_prediction, class_names)
    summary = parameter_summary(model)
    result = {
        **{key: config[key] for key in config if key != "resume"},
        "amp": use_amp,
        "precision": "amp" if use_amp else "fp32",
        "trainable_parameters": summary["trainable"],
        "total_parameters": summary["total"],
        "best_epoch": int(best_epoch),
        "epochs_ran": int(history[-1]["epoch"] + 1) if history else 0,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "mcc": metrics["mcc"],
        "roc_auc_ovr": metrics["roc_auc_ovr"],
        "training_time_sec": time.perf_counter() - started,
        "optimizer_steps": optimizer_steps,
        "status": "completed",
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "missing_classes": metrics["missing_classes"],
        "support": metrics["support"],
        "notes": "",
    }
    if stability_events:
        write_json(run_dir / "stability_events.json", stability_events)
    write_json(run_dir / "metrics.json", result)
    return result
