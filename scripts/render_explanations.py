"""Grad-CAM and PCA from checkpoints that already exist.

Fold 2 of E13 is the physical model behind the selected configuration's
out-of-fold error. The confirmation checkpoint is shown separately: its
epoch was chosen on fold 4.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import PlanktonDataset
from src.explainability import denormalize, grad_cam
from src.models import build_model, extract_features
from src.utils import choose_device, display_name, get_root, setup_matplotlib

CLASS_NAMES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]


def load_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model("resnet18", len(CLASS_NAMES), pretrained=False, strategy="full")
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    return model


def panel(model, frame: pd.DataFrame, device, path: Path, title: str) -> None:
    dataset = PlanktonDataset(frame, get_root() / "data" / "raw", 224, "P0", "A0", train=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    fig, axes = plt.subplots(2, len(frame), figsize=(2.4 * len(frame), 5.1))
    if len(frame) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for column, batch in enumerate(loader):
        images, labels, image_ids = batch
        images = images.to(device)
        camera, predicted = grad_cam(model, images)
        base = denormalize(images[0])
        heat = camera
        import cv2

        heat = cv2.resize(heat, (base.shape[1], base.shape[0]))
        colored = cv2.applyColorMap(np.clip(heat * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        overlay = np.clip(0.55 * base + 0.45 * colored, 0, 1)
        axes[0, column].imshow(base)
        axes[1, column].imshow(overlay)
        axes[0, column].set_axis_off()
        axes[1, column].set_axis_off()
        true_name = display_name(CLASS_NAMES[int(labels[0])])
        pred_name = display_name(CLASS_NAMES[int(predicted)])
        axes[0, column].set_title(f"{image_ids[0]}\n{true_name} → {pred_name}", fontsize=7)
    fig.suptitle(title)
    fig.savefig(path)
    plt.close(fig)


def pca_plot(model, frame, device, path: Path, title: str) -> None:
    from sklearn.decomposition import PCA

    dataset = PlanktonDataset(frame, get_root() / "data" / "raw", 224, "P0", "A0", train=False)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    features = []
    labels = []
    model.eval()
    with torch.no_grad():
        for images, batch_labels, _ids in loader:
            features.append(extract_features(model, images.to(device)).cpu().numpy())
            labels.append(batch_labels.numpy())
    matrix = np.concatenate(features)
    label_array = np.concatenate(labels)
    projected = PCA(n_components=2, random_state=42).fit_transform(matrix)
    variance = PCA(n_components=2, random_state=42).fit(matrix).explained_variance_ratio_
    fig, axis = plt.subplots(figsize=(6.2, 5.0))
    for class_index, name in enumerate(CLASS_NAMES):
        mask = label_array == class_index
        axis.scatter(projected[mask, 0], projected[mask, 1], s=18, alpha=0.85, label=display_name(name))
    axis.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% дисперсии)")
    axis.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% дисперсии)")
    axis.set_title(title)
    axis.legend()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    setup_matplotlib()
    root = get_root()
    device = choose_device()
    assignments = pd.read_csv(root / "data" / "splits" / "assignments.csv")
    fold2 = assignments[assignments["fold"] == 2].copy()
    wanted = [
        "IFCB1_2006_280_015132_02191",
        "IFCB1_2006_361_031856_01402",
        "IFCB1_2006_280_004304_00191",
        "IFCB1_2006_158_004408_01128",
    ]
    # The Mesodinium id above is not necessarily in fold 2. Keep ids that are.
    present = [image_id for image_id in wanted if image_id in set(fold2["image_id"])]
    rare = fold2[fold2["class_name"] != "Mesodinium_sp"].sort_values("image_id")
    chosen_ids = list(dict.fromkeys(present + rare["image_id"].head(4).tolist()))[:6]
    chosen = fold2[fold2["image_id"].isin(chosen_ids)].sort_values("image_id")
    model = load_model(root / "artifacts" / "checkpoints" / "E13_fold2_seed42_cv_val_amp" / "best.pt", device)
    panel(
        model,
        chosen,
        device,
        root / "artifacts" / "figures" / "gradcam_e13_fold2.png",
        "Grad-CAM в координатах letterbox. Чекпоинт E13, fold 2, эпоха выбрана на этом же фолде.",
    )
    pca_plot(
        model,
        fold2,
        device,
        root / "artifacts" / "figures" / "pca_e13_fold2.png",
        "PCA признаков E13 на validation фолда 2",
    )
    confirmation = assignments[assignments["fold"] == 4].sort_values(["class_name", "image_id"])
    sample = pd.concat(
        [confirmation[confirmation["class_name"] == name].head(2) for name in CLASS_NAMES],
        ignore_index=True,
    )
    confirm_model = load_model(
        root / "artifacts" / "checkpoints" / "E20T3_fold4_seed42_confirmation_amp" / "best.pt",
        device,
    )
    panel(
        confirm_model,
        sample,
        device,
        root / "artifacts" / "figures" / "gradcam_confirmation.png",
        "Grad-CAM подтверждения. Эпоха выбрана по fold 4, это не независимый тест.",
    )
    print("gradcam written", len(chosen), "fold2 panels")


if __name__ == "__main__":
    main()
