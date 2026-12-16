"""Morphology-preserving augmentations for IFCB plankton ROIs.

Orientation in the flow cytometer is not a taxonomic label: cells in this
subset appear at arbitrary angles, and the three classes are not defined by
left-right or up-down asymmetry. Flips and rotations model that acquisition
variability. Non-uniform scaling, elastic deformation, cutout, MixUp and
CutMix are implemented nowhere in the training path because they change
outline, aspect, or thin peripheral extensions that distinguish the classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.utils import load_protocol


@dataclass(frozen=True)
class AugmentParams:
    a1_rotation_deg: float = 15.0
    a1_brightness: float = 0.08
    a1_contrast: float = 0.08
    a2_scale_min: float = 0.9
    a2_scale_max: float = 1.1
    a2_brightness: float = 0.12
    a2_contrast: float = 0.12
    a2_noise_sigma: float = 6.0
    a2_translate: float = 0.05
    flip_probability: float = 0.5


def default_augment_params() -> AugmentParams:
    protocol = load_protocol()
    return AugmentParams(
        a1_rotation_deg=float(protocol["a1_rotation_deg"]),
        a1_brightness=float(protocol["a1_brightness"]),
        a1_contrast=float(protocol["a1_contrast"]),
        a2_scale_min=float(protocol["a2_scale_min"]),
        a2_scale_max=float(protocol["a2_scale_max"]),
        a2_brightness=float(protocol["a2_brightness"]),
        a2_contrast=float(protocol["a2_contrast"]),
        a2_noise_sigma=float(protocol["a2_noise_sigma"]),
        a2_translate=float(protocol["a2_translate"]),
        flip_probability=float(protocol["flip_probability"]),
    )


class _GlobalRng:
    """Adapter over the process-global NumPy RNG seeded by seed_epoch."""

    def random(self) -> float:
        return float(np.random.random())

    def uniform(self, low: float, high: float) -> float:
        return float(np.random.uniform(low, high))

    def normal(self, loc: float, scale: float, size: tuple[int, ...] | None = None):
        return np.random.normal(loc, scale, size)


def apply_augmentation(
    image: np.ndarray,
    level: str,
    fill: tuple[int, int, int],
    rng: _GlobalRng | np.random.Generator | None = None,
    params: AugmentParams | None = None,
) -> np.ndarray:
    if level in {"A0", "none"}:
        return image
    if level not in {"A1", "A2"}:
        raise KeyError(f"Unknown augmentation level {level}")
    rng = rng or _GlobalRng()
    params = params or default_augment_params()
    output = image
    if rng.random() < params.flip_probability:
        output = np.ascontiguousarray(output[:, ::-1])
    if rng.random() < params.flip_probability:
        output = np.ascontiguousarray(output[::-1, :])
    if level == "A1":
        angle = rng.uniform(-params.a1_rotation_deg, params.a1_rotation_deg)
        output = rotate_image(output, angle, fill)
        output = adjust_brightness_contrast(
            output,
            rng.uniform(-params.a1_brightness, params.a1_brightness),
            rng.uniform(-params.a1_contrast, params.a1_contrast),
        )
        return output
    angle = rng.uniform(0.0, 360.0)
    output = rotate_image(output, angle, fill)
    scale = rng.uniform(params.a2_scale_min, params.a2_scale_max)
    output = shift_scale(output, scale, params.a2_translate, fill, rng)
    output = adjust_brightness_contrast(
        output,
        rng.uniform(-params.a2_brightness, params.a2_brightness),
        rng.uniform(-params.a2_contrast, params.a2_contrast),
    )
    output = add_gaussian_noise(output, params.a2_noise_sigma, rng)
    return output


def rotate_image(image: np.ndarray, angle: float, fill: tuple[int, int, int]) -> np.ndarray:
    """Rotate without cropping corners. The border continues the background fill."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(float(matrix[0, 0]))
    sine = abs(float(matrix[0, 1]))
    new_width = max(1, int(round(height * sine + width * cosine)))
    new_height = max(1, int(round(height * cosine + width * sine)))
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def shift_scale(
    image: np.ndarray,
    scale: float,
    translate_fraction: float,
    fill: tuple[int, int, int],
    rng: _GlobalRng | np.random.Generator,
) -> np.ndarray:
    """Isotropic scale and a small translation. Aspect ratio is unchanged."""
    height, width = image.shape[:2]
    tx = rng.uniform(-translate_fraction, translate_fraction) * width
    ty = rng.uniform(-translate_fraction, translate_fraction) * height
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, 0.0, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def adjust_brightness_contrast(
    image: np.ndarray,
    brightness: float,
    contrast: float,
) -> np.ndarray:
    adjusted = image.astype(np.float32) * (1.0 + contrast) + brightness * 255.0
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: _GlobalRng | np.random.Generator,
) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)
