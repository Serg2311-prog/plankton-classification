"""Short overfit diagnostics for PlanktonResNet and a frozen ResNet18 head.

The subset is taken only from the training side of development fold 0
(folds 1–3). Fold 0 validation and fold 4 are excluded by assertion.
Results are stored under artifacts/diagnostics and are not part of the
model-comparison tables.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import PlanktonDataset, split_frame
from src.evaluation import compute_metrics
from src.models import apply_train_mode, build_model, parameter_summary
from src.utils import choose_device, get_data_root, get_root, set_seed, setup_matplotlib

CLASS_NAMES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
PER_CLASS = 6
MAX_EPOCHS = 40
PATIENCE_PERFECT = 3


def balanced_subset(assignments: pd.DataFrame) -> pd.DataFrame:
    train = split_frame(assignments, 0, "train_dev")
    forbidden = set(assignments.loc[assignments["fold"].isin([0, 4]), "image_id"])
    if set(train["image_id"]) & forbidden:
        raise RuntimeError("Train subset overlaps validation fold 0 or confirmation fold 4")
    parts = []
    for label in range(3):
        block = train[train["label"] == label].sort_values("image_id")
        if len(block) < PER_CLASS:
            raise RuntimeError(f"Class {label} has only {len(block)} training images")
        parts.append(block.head(PER_CLASS))
    subset = pd.concat(parts, ignore_index=True)
    if set(subset["image_id"]) & forbidden:
        raise RuntimeError("Selected ids include a held-out image")
    return subset


def memorization(model, frame, data_root, device, class_names):
    dataset = PlanktonDataset(frame, data_root, 224, "P0", "A0", train=False)
    loader = DataLoader(dataset, batch_size=6, shuffle=False, num_workers=0)
    model.eval()
    logits_all = []
    y_true = []
    with torch.no_grad():
        for images, labels, _image_ids in loader:
            images = images.to(device)
            logits = model(images)
            logits_all.append(logits.float().cpu())
            y_true.append(labels)
    logits = torch.cat(logits_all)
    y_true_np = torch.cat(y_true).numpy()
    probabilities = torch.softmax(logits, dim=1).numpy()
    predictions = probabilities.argmax(axis=1)
    metrics = compute_metrics(y_true_np, predictions, probabilities, class_names)
    return {
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "predictions": {str(k): int(v) for k, v in zip(*np.unique(predictions, return_counts=True))},
        "logit_min": float(logits.min()),
        "logit_max": float(logits.max()),
        "logit_mean_by_true_class": {
            class_names[label]: [float(x) for x in logits[y_true_np == label].mean(dim=0)]
            for label in range(3)
            if np.any(y_true_np == label)
        },
    }


def run_one(name: str, architecture: str, strategy: str, pretrained: bool, use_amp: bool, frame, data_root, device) -> dict:
    set_seed(42)
    model = build_model(architecture, 3, pretrained=pretrained, strategy=strategy)
    model.to(device)
    summary = parameter_summary(model)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and device.type == "cuda")
    criterion = torch.nn.CrossEntropyLoss()
    dataset = PlanktonDataset(frame, data_root, 224, "P0", "A0", train=True)
    loader = DataLoader(dataset, batch_size=6, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(42))
    history = []
    perfect = 0
    started = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        if architecture == "resnet18" and strategy in {"feature_extraction", "partial"}:
            apply_train_mode(model, strategy)
        else:
            model.train()
        total_loss = 0.0
        seen = 0
        overflows = 0
        grad_norm = 0.0
        steps = 0
        for images, labels, _image_ids in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss.detach()):
                raise RuntimeError(f"{name} epoch {epoch}: non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite = True
            for parameter in parameters:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    finite = False
                    break
            if not finite:
                scaler.step(optimizer)
                scaler.update()
                overflows += 1
                continue
            grad_norm += float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach()) * int(labels.shape[0])
            seen += int(labels.shape[0])
            steps += 1
        learning_mode = bool(model.training)
        memo = memorization(model, frame, data_root, device, CLASS_NAMES)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / seen if seen else None,
            "steps": steps,
            "overflows": overflows,
            "grad_norm_mean": grad_norm / steps if steps else None,
            "amp_scale": float(scaler.get_scale()) if use_amp and device.type == "cuda" else None,
            "learning_mode": learning_mode,
            **{key: memo[key] for key in ("macro_f1", "accuracy", "predictions", "logit_min", "logit_max")},
        }
        history.append(row)
        print(
            f"{name} epoch {epoch + 1}/{MAX_EPOCHS} loss={row['train_loss']:.4f} "
            f"train_macro_f1={row['macro_f1']:.4f} pred={row['predictions']} "
            f"grad={row['grad_norm_mean']:.4f} overflow={overflows}",
            flush=True,
        )
        perfect = perfect + 1 if row["macro_f1"] >= 0.999 else 0
        if perfect >= PATIENCE_PERFECT:
            break
    elapsed = time.perf_counter() - started
    final = memorization(model, frame, data_root, device, CLASS_NAMES)
    destination = get_root() / "artifacts" / "diagnostics" / name
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
    payload = {
        "diagnostic_id": name,
        "included_in_model_comparison": False,
        "architecture": architecture,
        "strategy": strategy,
        "pretrained": pretrained,
        "amp": bool(use_amp and device.type == "cuda"),
        "fold_protocol": "train images of development fold 0 only; folds 0 and 4 excluded",
        "n_images": int(len(frame)),
        "class_counts": frame["class_name"].value_counts().to_dict(),
        "image_ids": frame["image_id"].tolist(),
        "parameters": summary,
        "epochs_ran": len(history),
        "seconds": elapsed,
        "final_train_macro_f1": final["macro_f1"],
        "final_predictions": final["predictions"],
        "logit_mean_by_true_class": final["logit_mean_by_true_class"],
        "best_train_macro_f1": max(row["macro_f1"] for row in history),
        "loss_first": history[0]["train_loss"],
        "loss_last": history[-1]["train_loss"],
    }
    (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    root = get_root()
    assignments = pd.read_csv(root / "data" / "splits" / "assignments.csv")
    frame = balanced_subset(assignments)
    device = choose_device()
    print(f"device={device} n={len(frame)} folds={sorted(frame['fold'].unique().tolist())}", flush=True)
    runs = [
        ("DIAG_PNET_FP32", "plankton_resnet", "scratch", False, False),
        ("DIAG_PNET_AMP", "plankton_resnet", "scratch", False, True),
        ("DIAG_FE_FP32", "resnet18", "feature_extraction", True, False),
        ("DIAG_FE_AMP", "resnet18", "feature_extraction", True, True),
    ]
    summaries = []
    for spec in runs:
        summaries.append(run_one(*spec, frame=frame, data_root=get_data_root(), device=device))
    failed = [item["diagnostic_id"] for item in summaries if item["best_train_macro_f1"] < 0.99]
    report = {"device": str(device), "runs": summaries, "failed_to_memorize": failed}
    path = root / "artifacts" / "diagnostics" / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    setup_matplotlib()
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for item in summaries:
        history = pd.read_csv(root / "artifacts" / "diagnostics" / item["diagnostic_id"] / "history.csv")
        axis.plot(history["epoch"] + 1, history["macro_f1"], label=item["diagnostic_id"])
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Macro-F1 на обучающем подмножестве")
    axis.set_ylim(0, 1.05)
    axis.set_title("Диагностика переобучения, не сравнение моделей")
    axis.legend(fontsize=8)
    fig.savefig(root / "artifacts" / "figures" / "diagnostic_overfit.png")
    plt.close(fig)
    print(json.dumps({"failed_to_memorize": failed, "seconds": {item["diagnostic_id"]: round(item["seconds"], 1) for item in summaries}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
