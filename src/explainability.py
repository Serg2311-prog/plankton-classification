"""Error grids, Grad-CAM, and a PCA view of penultimate features.

Grad-CAM is a localization cue, not evidence of a causal feature.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.models import extract_features
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, read_image
from src.utils import display_name, setup_matplotlib


def denormalize(image: torch.Tensor) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    array = image.detach().cpu().numpy() * std + mean
    array = np.clip(array, 0.0, 1.0)
    return np.transpose(array, (1, 2, 0))


def grad_cam(model: torch.nn.Module, images: torch.Tensor, class_index: int | None = None) -> np.ndarray:
    target = model.cam_target
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    forward = target.register_forward_hook(forward_hook)
    backward = target.register_full_backward_hook(backward_hook)
    was_training = model.training
    model.eval()
    scores = model(images)
    if class_index is None:
        class_index = int(scores.argmax(dim=1)[0].item())
    model.zero_grad(set_to_none=True)
    scores[0, class_index].backward()
    weights = gradients["value"].mean(dim=(2, 3), keepdim=True)
    camera = torch.relu((weights * activations["value"]).sum(dim=1))[0]
    camera = camera - camera.min()
    if float(camera.detach().max()) > 0:
        camera = camera / camera.detach().max()
    forward.remove()
    backward.remove()
    if was_training:
        model.train()
    return camera.detach().cpu().numpy(), class_index


def _overlay(image: np.ndarray, camera: np.ndarray) -> np.ndarray:
    import cv2

    heat = cv2.resize(camera, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat_u8 = np.clip(heat * 255, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = image.astype(np.float32)
    if base.max() > 1.5:
        base = base / 255.0
    return np.clip(0.55 * base + 0.45 * colored, 0, 1)


def save_error_grid(
    frame: pd.DataFrame,
    data_root: Path,
    class_names: list[str],
    path: Path,
    limit: int = 6,
) -> None:
    setup_matplotlib()
    wrong = frame[frame["y_true"] != frame["y_pred"]].copy()
    if "confidence" not in wrong.columns and wrong.shape[0]:
        proba_cols = [column for column in wrong.columns if column.startswith("proba_")]
        wrong["confidence"] = wrong[proba_cols].max(axis=1)
    wrong = wrong.sort_values("confidence", ascending=False).head(limit)
    correct = frame[frame["y_true"] == frame["y_pred"]].copy()
    proba_cols = [column for column in frame.columns if column.startswith("proba_")]
    if proba_cols:
        correct["confidence"] = correct[proba_cols].max(axis=1)
        low = frame.copy()
        low["confidence"] = low[proba_cols].max(axis=1)
        low = low.sort_values("confidence", ascending=True).head(limit)
    else:
        low = frame.head(0)
    correct = correct.sort_values("confidence", ascending=False).groupby("y_true").head(1)
    panels = [
        ("уверенные ошибки", wrong),
        ("низкая уверенность", low),
        ("уверенные верные", correct),
    ]
    fig, axes = plt.subplots(len(panels), limit, figsize=(limit * 2.1, 7.2))
    lookup = frame.drop_duplicates("image_id").set_index("image_id") if "relative_path" in frame.columns else None
    for row, (title, subset) in enumerate(panels):
        for column in range(limit):
            axis = axes[row, column]
            axis.set_axis_off()
            if column >= len(subset):
                continue
            record = subset.iloc[column]
            image_path = data_root / record.relative_path
            axis.imshow(read_image(str(image_path)))
            true_name = display_name(class_names[int(record.y_true)])
            pred_name = display_name(class_names[int(record.y_pred)])
            axis.set_title(f"{true_name} → {pred_name}", fontsize=8)
        axes[row, 0].set_ylabel(title)
    fig.suptitle("Разбор предсказаний на out-of-fold выборке")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    del lookup


def save_gradcam_grid(
    model: torch.nn.Module,
    loader,
    class_names: list[str],
    device: torch.device,
    path: Path,
    limit: int = 6,
) -> None:
    setup_matplotlib()
    model.eval()
    shown = 0
    fig, axes = plt.subplots(2, limit, figsize=(limit * 2.2, 4.8))
    for batch in loader:
        images, labels, _image_ids = batch
        images = images.to(device)
        for index in range(images.shape[0]):
            if shown >= limit:
                break
            sample = images[index : index + 1]
            camera, predicted = grad_cam(model, sample)
            base = denormalize(sample[0])
            axes[0, shown].imshow(base)
            axes[0, shown].set_axis_off()
            axes[1, shown].imshow(_overlay(base, camera))
            axes[1, shown].set_axis_off()
            true_name = display_name(class_names[int(labels[index])])
            pred_name = display_name(class_names[predicted])
            axes[0, shown].set_title(f"{true_name} → {pred_name}", fontsize=8)
            shown += 1
        if shown >= limit:
            break
    fig.suptitle("Grad-CAM последнего свёрточного слоя")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_pca(
    model: torch.nn.Module,
    loader,
    class_names: list[str],
    device: torch.device,
    path: Path,
) -> dict:
    setup_matplotlib()
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for batch in loader:
            images, batch_labels, _image_ids = batch
            embedding = extract_features(model, images.to(device))
            features.append(embedding.cpu().numpy())
            labels.append(batch_labels.numpy())
    matrix = np.concatenate(features)
    label_array = np.concatenate(labels)
    components = min(2, matrix.shape[0], matrix.shape[1])
    if components < 2:
        return {"explained_variance_ratio": None}
    projected = PCA(n_components=2, random_state=42).fit_transform(matrix)
    variance = PCA(n_components=2, random_state=42).fit(matrix).explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for class_index, name in enumerate(class_names):
        mask = label_array == class_index
        ax.scatter(projected[mask, 0], projected[mask, 1], s=16, alpha=0.8, label=display_name(name))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA признаков перед классификатором")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return {"explained_variance_ratio": [float(value) for value in variance]}
