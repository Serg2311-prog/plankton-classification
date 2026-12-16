"""PlanktonResNet and ResNet18 builders, including freeze policies."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.utils import get_out_root, get_root, load_protocol


def gn_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.norm1 = nn.GroupNorm(gn_groups(out_channels), out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.norm2 = nn.GroupNorm(gn_groups(out_channels), out_channels)
        self.act = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
                nn.GroupNorm(gn_groups(out_channels), out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class PlanktonResNet(nn.Module):
    """Compact residual CNN trained from scratch.

    GroupNorm replaces BatchNorm so the network remains defined for the
    batch sizes required by the study (8, 16, 32) and does not depend on
    batch-wise running statistics. Spatial size is reduced by strided
    convolutions inside residual blocks, not by an aggressive stem.
    """

    def __init__(self, num_classes: int, dropout: float | None = None) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if dropout is None:
            dropout = float(load_protocol()["dropout"])
        widths = (32, 64, 128, 256)
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(gn_groups(widths[0]), widths[0]),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._stage(widths[0], widths[0], blocks=2, stride=1)
        self.layer2 = self._stage(widths[0], widths[1], blocks=2, stride=2)
        self.layer3 = self._stage(widths[1], widths[2], blocks=2, stride=2)
        self.layer4 = self._stage(widths[2], widths[3], blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.fc = nn.Linear(widths[3], num_classes)
        self.cam_target = self.layer4[-1].conv2

    @staticmethod
    def _stage(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(self.forward_features(x)))


def resnet18_weights_path() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("PLANKTON_WEIGHTS")
    if env:
        candidates.append(Path(env))
    candidates.append(get_root() / "weights" / "resnet18_imagenet.pth")
    candidates.append(get_out_root() / "weights" / "resnet18_imagenet.pth")
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1_000_000:
            return path
    return None


def _load_state_dict(path: Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload and not any(
        key.startswith("conv1") for key in payload
    ):
        payload = payload["state_dict"]
    return payload


def build_resnet18(num_classes: int, pretrained: bool) -> nn.Module:
    model = resnet18(weights=None)
    if pretrained:
        path = resnet18_weights_path()
        if path is not None:
            model.load_state_dict(_load_state_dict(path), strict=True)
        else:
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.cam_target = model.layer4[-1].conv2
    return model


def apply_freeze(model: nn.Module, strategy: str) -> None:
    if strategy in {"scratch", "full", "none"}:
        for parameter in model.parameters():
            parameter.requires_grad = True
        return
    if strategy == "feature_extraction":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        return
    if strategy == "partial":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        return
    raise KeyError(f"Unknown fine-tuning strategy {strategy}")


def apply_train_mode(model: nn.Module, strategy: str) -> None:
    """Train mode that does not update BatchNorm statistics in frozen blocks."""
    model.train()
    if strategy == "feature_extraction":
        model.eval()
        return
    if strategy == "partial":
        model.conv1.eval()
        model.bn1.eval()
        model.relu.eval()
        model.maxpool.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()
        model.layer4.train()
        model.fc.train()


def build_model(architecture: str, num_classes: int, pretrained: bool, strategy: str) -> nn.Module:
    if architecture == "plankton_resnet":
        model = PlanktonResNet(num_classes)
        apply_freeze(model, "scratch")
        return model
    if architecture == "resnet18":
        model = build_resnet18(num_classes, pretrained=pretrained)
        apply_freeze(model, strategy)
        return model
    raise KeyError(f"Unknown architecture {architecture}")


def parameter_summary(model: nn.Module) -> dict[str, float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total": int(total),
        "trainable": int(trainable),
        "trainable_fraction": float(trainable / total) if total else 0.0,
    }


def estimate_macs(model: nn.Module, image_size: int = 224) -> int:
    """Multiply-adds for one image. Conv and linear layers only."""
    macs = 0
    hooks = []

    def conv_hook(module: nn.Conv2d, _inputs, output: torch.Tensor) -> None:
        nonlocal macs
        _batch, out_channels, height, width = output.shape
        macs += (
            out_channels
            * (module.in_channels // module.groups)
            * module.kernel_size[0]
            * module.kernel_size[1]
            * height
            * width
        )

    def linear_hook(module: nn.Linear, _inputs, _output) -> None:
        nonlocal macs
        macs += module.in_features * module.out_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, image_size, image_size))
    if was_training:
        model.train()
    for hook in hooks:
        hook.remove()
    return int(macs)


def extract_features(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_features"):
        return model.forward_features(images)
    x = model.conv1(images)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
