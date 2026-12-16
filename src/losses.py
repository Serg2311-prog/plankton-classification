"""Classification losses and class-imbalance weights.

Weighted loss and random oversampling are alternative strategies.
They are never enabled together.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """w_c = N / (K * N_c), computed from one training split only."""
    labels = np.asarray(labels)
    total = int(labels.shape[0])
    weights = np.zeros(n_classes, dtype=np.float64)
    if total == 0:
        return weights
    for class_index in range(n_classes):
        count = int(np.sum(labels == class_index))
        if count > 0:
            weights[class_index] = total / (n_classes * count)
    return weights


def sample_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    per_class = np.zeros(n_classes, dtype=np.float64)
    positive = counts > 0
    per_class[positive] = 1.0 / counts[positive]
    return per_class[labels]


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al.), with optional alpha as class weights.

    Alpha is applied to the unweighted log-probability. It is not combined
    with WeightedRandomSampler.
    """

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=1)
        log_pt = log_probabilities.gather(1, target.unsqueeze(1)).squeeze(1)
        probability = log_pt.exp()
        loss = -(1.0 - probability).pow(self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def build_criterion(
    strategy: str,
    labels: np.ndarray,
    n_classes: int,
    focal_gamma: float = 2.0,
) -> tuple[nn.Module, np.ndarray | None, np.ndarray | None]:
    """Return criterion, per-sample sampler weights, and class weights used.

    Sampler weights are returned only for I2. Class-weight tensors are attached
    only for I1 and I3.
    """
    weights = class_weights(labels, n_classes)
    if strategy == "I0":
        return nn.CrossEntropyLoss(), None, None
    if strategy == "I1":
        tensor = torch.tensor(weights, dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=tensor), None, weights
    if strategy == "I2":
        return nn.CrossEntropyLoss(), sample_weights(labels, n_classes), None
    if strategy == "I3":
        tensor = torch.tensor(weights, dtype=torch.float32)
        return FocalLoss(gamma=focal_gamma, weight=tensor), None, weights
    raise KeyError(f"Unknown imbalance strategy {strategy}")
