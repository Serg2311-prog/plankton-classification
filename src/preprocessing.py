"""Image reading, filters, letterbox resize, and normalization.

IFCB ROIs in this subset are grayscale with a light gray background.
Padding and rotation borders use a high percentile of the border pixels
so the canvas continues that background instead of introducing a black frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FilterParams:
    gaussian_sigma: float = 0.7
    clahe_clip_limit: float = 2.0
    clahe_tile: int = 8


def default_filter_params() -> FilterParams:
    from src.utils import load_protocol

    protocol = load_protocol()
    return FilterParams(
        gaussian_sigma=float(protocol["gaussian_sigma"]),
        clahe_clip_limit=float(protocol["clahe_clip_limit"]),
        clahe_tile=int(protocol["clahe_tile"]),
    )


def read_image(path: str) -> np.ndarray:
    """Return a uint8 RGB array. Grayscale sources are repeated to three channels."""
    with Image.open(path) as image:
        image.load()
        converted = image.convert("RGB")
        array = np.array(converted, dtype=np.uint8, copy=True)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image, got {array.shape} from {path}")
    return array


def image_properties(path: str) -> dict:
    """Metadata that does not depend on the training preprocessing."""
    with Image.open(path) as image:
        image.load()
        mode = image.mode
        width, height = image.size
        bands = image.getbands()
        gray = np.array(image.convert("L"), dtype=np.uint8, copy=True)
    bit_depth = {
        "1": 1,
        "L": 8,
        "P": 8,
        "RGB": 8,
        "RGBA": 8,
        "I;16": 16,
        "I": 32,
        "F": 32,
    }.get(mode)
    channels = 1 if mode == "L" else len(bands)
    return {
        "mode": mode,
        "width": int(width),
        "height": int(height),
        "bit_depth": bit_depth,
        "channels": int(channels),
        "gray": gray,
    }


def estimate_fill(image: np.ndarray, percentile: float = 90.0) -> tuple[int, int, int]:
    """Background color from the border.

    The cell is darker than the IFCB background. A high percentile keeps the
    estimate on the light background when the organism touches the frame.
    """
    if image.ndim != 3:
        raise ValueError("estimate_fill expects HxWx3")
    height, width = image.shape[:2]
    thickness = max(1, min(2, height // 10, width // 10))
    strips = np.concatenate(
        [
            image[:thickness].reshape(-1, 3),
            image[-thickness:].reshape(-1, 3),
            image[:, :thickness].reshape(-1, 3),
            image[:, -thickness:].reshape(-1, 3),
        ],
        axis=0,
    )
    values = np.percentile(strips, percentile, axis=0)
    return tuple(int(np.clip(round(float(v)), 0, 255)) for v in values)


def apply_filter(
    image: np.ndarray,
    name: str,
    params: FilterParams | None = None,
) -> np.ndarray:
    """Apply a named preprocessing filter. P0 returns the image unchanged."""
    if name in {"P0", "none"}:
        return image
    params = params or default_filter_params()
    if name == "P1":
        blurred = cv2.GaussianBlur(
            image,
            (0, 0),
            sigmaX=float(params.gaussian_sigma),
            sigmaY=float(params.gaussian_sigma),
            borderType=cv2.BORDER_REPLICATE,
        )
        return blurred
    if name == "P2":
        return _clahe_rgb(image, params)
    if name == "P3":
        return _clahe_rgb(apply_filter(image, "P1", params), params)
    raise KeyError(f"Unknown filter {name}")


def _clahe_rgb(image: np.ndarray, params: FilterParams) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(params.clahe_clip_limit),
        tileGridSize=(int(params.clahe_tile), int(params.clahe_tile)),
    )
    equalized = clahe.apply(lightness)
    merged = cv2.merge([equalized, channel_a, channel_b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def letterbox(
    image: np.ndarray,
    size: int = 224,
    fill: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Fit the image inside a square canvas without changing aspect ratio."""
    if size < 1:
        raise ValueError("size must be positive")
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, min(size, int(round(width * scale))))
    new_height = max(1, min(size, int(round(height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:] = fill if fill is not None else estimate_fill(image)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas


def to_normalized_tensor(
    image: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    array = image.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    array = (array - mean_arr) / std_arr
    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(array))


class ImageTransform:
    """Filter, optional augmentation, letterbox, ImageNet normalization."""

    def __init__(
        self,
        image_size: int,
        preprocessing: str,
        augmentation: str,
        train: bool,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        filter_params: FilterParams | None = None,
    ) -> None:
        self.image_size = image_size
        self.preprocessing = preprocessing
        self.augmentation = augmentation if train else "A0"
        self.train = train
        self.mean = mean
        self.std = std
        self.filter_params = filter_params or default_filter_params()

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        from src.augmentations import apply_augmentation

        filtered = apply_filter(image, self.preprocessing, self.filter_params)
        fill = estimate_fill(filtered)
        if self.train and self.augmentation not in {"A0", "none"}:
            filtered = apply_augmentation(filtered, self.augmentation, fill)
        boxed = letterbox(filtered, self.image_size, fill)
        return to_normalized_tensor(boxed, self.mean, self.std)
