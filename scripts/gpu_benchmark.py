"""Measure a few GPU epochs. No result is invented when CUDA is absent."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.budget import program_upper_bound
from src.data import make_loader, split_frame
from src.losses import build_criterion
from src.models import build_model, resnet18_weights_path
from src.training import TrainingDiverged, fit_model
from src.utils import choose_device, get_data_root, get_out_root, load_protocol, write_json


PROFILES = [
    ("plankton_resnet", "plankton_resnet", False, "scratch"),
    ("resnet18_scratch", "resnet18", False, "scratch"),
    ("resnet18_feature", "resnet18", True, "feature_extraction"),
    ("resnet18_partial", "resnet18", True, "partial"),
    ("resnet18_full", "resnet18", True, "full"),
]


def _one_profile(name, architecture, pretrained, strategy, assignments, data_root, class_names, protocol, device):
    fold = int(protocol["dev_folds"][0])
    train_frame = split_frame(assignments, fold, "train_dev")
    val_frame = split_frame(assignments, fold, "val_dev")
    epochs = 2
    run_dir = get_out_root() / "artifacts" / "checkpoints" / f"benchmark_{name}"
    if run_dir.exists():
        for path in run_dir.glob("*"):
            if path.is_file():
                path.unlink()
    criterion, _, _ = build_criterion("I0", train_frame["label"].to_numpy(), len(class_names))

    def factory(epoch: int):
        return make_loader(
            train_frame,
            data_root,
            int(protocol["image_size"]),
            "P0",
            "A1",
            True,
            int(protocol["base_batch_size"]),
            seed=1000 + epoch,
            num_workers=0,
        )

    train_eval = make_loader(
        train_frame, data_root, int(protocol["image_size"]), "P0", "A1", False,
        int(protocol["base_batch_size"]), seed=1000, num_workers=0,
    )
    val_loader = make_loader(
        val_frame, data_root, int(protocol["image_size"]), "P0", "A1", False,
        int(protocol["base_batch_size"]), seed=1000, num_workers=0,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_model(architecture, len(class_names), pretrained=pretrained, strategy=strategy)
    config = {
        "experiment_id": f"benchmark_{name}",
        "architecture": architecture,
        "finetune_strategy": strategy,
        "learning_rate": float(protocol["learning_rate"]),
        "weight_decay": float(protocol["weight_decay"]),
        "max_epochs": epochs,
        "patience": epochs + 1,
        "seed": 1000,
        "grad_clip": float(protocol["grad_clip"]),
        "scheduler_factor": float(protocol["scheduler_factor"]),
        "scheduler_patience": int(protocol["scheduler_patience"]),
        "min_lr": float(protocol["min_lr"]),
        "amp": True,
        "resume": False,
        "prediction_path": str(run_dir / "pred.csv"),
    }
    started = time.perf_counter()
    try:
        fit_model(
            model, factory, train_eval, val_loader, criterion, class_names, config, run_dir, device,
        )
    except TrainingDiverged as exc:
        write_json(
            run_dir / "metrics.json",
            {
                "experiment_id": config["experiment_id"],
                "status": "diverged",
                "amp": bool(config["amp"]),
                "precision": "amp" if config["amp"] else "fp32",
                "notes": str(exc),
            },
        )
        raise
    elapsed = time.perf_counter() - started
    history_path = run_dir / "history.csv"
    epoch_seconds = []
    if history_path.exists():
        import pandas as pd

        epoch_seconds = [float(value) for value in pd.read_csv(history_path)["epoch_seconds"]]
    memory_mb = None
    if device.type == "cuda":
        memory_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return {
        "epoch_seconds": epoch_seconds,
        "epoch_seconds_mean": float(sum(epoch_seconds) / len(epoch_seconds)) if epoch_seconds else None,
        "wall_seconds": elapsed,
        "max_memory_mb": memory_mb,
        "epochs_measured": len(epoch_seconds),
    }


def main() -> int:
    device = choose_device()
    out = get_out_root() / "artifacts" / "metrics" / "gpu_benchmark.json"
    if device.type != "cuda":
        print(
            "GPU benchmark не выполнен: CUDA недоступна. "
            "Время экспериментов по коэффициенту CPU/GPU не оценивается.",
            flush=True,
        )
        return 2
    from scripts.run_all import ensure_manifest, ensure_raw, ensure_splits

    weights = resnet18_weights_path()
    if weights is None:
        print("GPU benchmark остановлен: файл весов ResNet18 не найден.", flush=True)
        return 2
    data_root = get_data_root()
    out_root = get_out_root()
    ensure_raw(data_root)
    manifest = ensure_manifest(data_root, out_root)
    assignments, _meta = ensure_splits(manifest, out_root)
    class_names = sorted(assignments["class_name"].unique())
    protocol = load_protocol()
    profiles = {}
    for name, architecture, pretrained, strategy in PROFILES:
        print(f"benchmark {name}", flush=True)
        profiles[name] = _one_profile(
            name, architecture, pretrained, strategy, assignments, data_root, class_names, protocol, device,
        )
        if name == "plankton_resnet":
            checkpoint = get_out_root() / "artifacts" / "checkpoints" / "benchmark_plankton_resnet" / "best.pt"
            restored = build_model("plankton_resnet", len(class_names), pretrained=False, strategy="scratch")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            restored.load_state_dict(payload["model"])
            restored.to(device)
            batch = next(iter(make_loader(
                split_frame(assignments, int(protocol["dev_folds"][0]), "val_dev").head(2),
                data_root, 224, "P0", "A0", False, 2, seed=0, num_workers=0,
            )))
            with torch.no_grad():
                logits = restored(batch[0].to(device))
            if logits.shape[0] != 2 or not torch.isfinite(logits).all():
                raise RuntimeError("checkpoint restore failed")
            print("checkpoint roundtrip ok", flush=True)
    means = {
        name: row["epoch_seconds_mean"]
        for name, row in profiles.items()
        if row.get("epoch_seconds_mean")
    }
    payload = {
        "device": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "amp": True,
        "epochs_per_profile": 2,
        "batch_size": int(protocol["base_batch_size"]),
        "profiles": profiles,
        "program": program_upper_bound(means, max_epochs=int(protocol["max_epochs"])),
        "weights_loaded": True,
    }
    write_json(out, payload)
    print("benchmark written", out, flush=True)
    bound = payload["program"]["upper_bound_seconds"]
    print(f"program upper bound seconds {bound:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
