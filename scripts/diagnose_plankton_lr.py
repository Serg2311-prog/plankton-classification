"""One extra PlanktonResNet diagnostic at a larger learning rate.

Same 18-image training subset as diagnose_overfit.py. Not a model-comparison run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.diagnose_overfit import CLASS_NAMES, balanced_subset, memorization
from src.data import PlanktonDataset
from src.models import PlanktonResNet, parameter_summary
from src.utils import choose_device, get_data_root, get_root, set_seed


def main() -> None:
    root = get_root()
    frame = balanced_subset(pd.read_csv(root / "data" / "splits" / "assignments.csv"))
    device = choose_device()
    set_seed(42)
    model = PlanktonResNet(3, dropout=0.0).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-3, weight_decay=0.0)
    criterion = torch.nn.CrossEntropyLoss()
    loader = DataLoader(
        PlanktonDataset(frame, get_data_root(), 224, "P0", "A0", train=True),
        batch_size=6,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )
    history = []
    started = time.perf_counter()
    for epoch in range(40):
        model.train()
        total = 0.0
        seen = 0
        for images, labels, _ids in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            total += float(loss.detach()) * int(labels.shape[0])
            seen += int(labels.shape[0])
        memo = memorization(model, frame, get_data_root(), device, CLASS_NAMES)
        history.append({"epoch": epoch, "train_loss": total / seen, "macro_f1": memo["macro_f1"]})
        print(f"DIAG_PNET_LR3E3 epoch {epoch + 1} loss={total / seen:.4f} f1={memo['macro_f1']:.4f}", flush=True)
        if memo["macro_f1"] >= 0.999 and epoch > 2 and history[-2]["macro_f1"] >= 0.999 and history[-3]["macro_f1"] >= 0.999:
            break
    payload = {
        "diagnostic_id": "DIAG_PNET_LR3E3",
        "included_in_model_comparison": False,
        "note": "dropout 0, lr 3e-3, weight decay 0, FP32, same images as the protocol-rate diagnostic",
        "parameters": parameter_summary(model),
        "seconds": time.perf_counter() - started,
        "epochs_ran": len(history),
        "best_train_macro_f1": max(row["macro_f1"] for row in history),
        "final_train_macro_f1": history[-1]["macro_f1"],
        "loss_first": history[0]["train_loss"],
        "loss_last": history[-1]["train_loss"],
    }
    destination = root / "artifacts" / "diagnostics" / "DIAG_PNET_LR3E3"
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
    (destination / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
