"""Exploratory figures and dataset summary. No model training."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import hamming
from src.preprocessing import apply_filter, letterbox, read_image
from src.utils import display_name, setup_matplotlib, write_json


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def class_summary(manifest: pd.DataFrame) -> dict:
    readable = manifest[manifest["is_readable"]]
    counts = readable["class_name"].value_counts().to_dict()
    total = int(len(readable))
    largest = max(counts.values()) if counts else 0
    smallest = min(counts.values()) if counts else 0
    return {
        "n_files": int(len(manifest)),
        "n_readable": total,
        "n_unreadable": int((~manifest["is_readable"]).sum()),
        "class_counts": {key: int(value) for key, value in counts.items()},
        "class_fractions": {key: value / total for key, value in counts.items()} if total else {},
        "imbalance_ratio": float(largest / smallest) if smallest else None,
        "n_near_blank": int(readable["is_near_blank"].sum()) if total else 0,
        "n_low_contrast": int(readable["is_low_contrast"].sum()) if total else 0,
        "n_exact_pixel_duplicate_images": int(readable["pixel_sha256"].duplicated(keep=False).sum())
        if total
        else 0,
        "modes": readable["mode"].value_counts().to_dict() if total else {},
        "bit_depths": {
            str(key): int(value)
            for key, value in readable["bit_depth"].value_counts(dropna=False).items()
        }
        if total
        else {},
        "width": _numeric_summary(readable["width"]) if total else {},
        "height": _numeric_summary(readable["height"]) if total else {},
        "aspect_ratio": _numeric_summary(readable["aspect_ratio"]) if total else {},
        "brightness_mean": _numeric_summary(readable["brightness_mean"]) if total else {},
        "contrast_std": _numeric_summary(readable["contrast_std"]) if total else {},
    }


def _numeric_summary(series: pd.Series) -> dict:
    values = series.astype(float)
    return {
        "min": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _closest_pairs(frame: pd.DataFrame, limit: int, cross_class: bool) -> list[tuple[int, str, str]]:
    hashes = [int(value, 16) for value in frame["dhash"]]
    ids = frame["image_id"].tolist()
    classes = frame["class_name"].tolist()
    pairs = []
    for left in range(len(frame)):
        for right in range(left + 1, len(frame)):
            if cross_class and classes[left] == classes[right]:
                continue
            if not cross_class and classes[left] != classes[right]:
                continue
            pairs.append((hamming(hashes[left], hashes[right]), ids[left], ids[right]))
    pairs.sort(key=lambda item: item[0])
    return pairs[:limit]


def run_eda(manifest: pd.DataFrame, data_root: Path, figure_dir: Path) -> dict:
    setup_matplotlib()
    figure_dir.mkdir(parents=True, exist_ok=True)
    readable = manifest[manifest["is_readable"]].copy()
    summary = class_summary(manifest)
    _plot_class_counts(readable, figure_dir / "class_distribution.png")
    _plot_sizes(readable, figure_dir / "size_scatter.png")
    _plot_size_box(readable, figure_dir / "size_by_class.png")
    _plot_hist(readable, "aspect_ratio", "Соотношение сторон", figure_dir / "aspect_ratio.png")
    _plot_hist(readable, "brightness_mean", "Средняя яркость", figure_dir / "brightness.png")
    _plot_hist(readable, "contrast_std", "Контраст (СКО яркости)", figure_dir / "contrast.png")
    _plot_examples(readable, data_root, figure_dir / "examples_by_class.png", per_class=6)
    _plot_within_class(readable, data_root, figure_dir / "within_class_variation.png")
    cross = _closest_pairs(readable, limit=6, cross_class=True)
    within = _closest_pairs(readable, limit=6, cross_class=False)
    summary["closest_cross_class"] = [
        {"hamming": int(dist), "image_a": left, "image_b": right} for dist, left, right in cross
    ]
    summary["closest_within_class"] = [
        {"hamming": int(dist), "image_a": left, "image_b": right} for dist, left, right in within
    ]
    _plot_pairs(readable, data_root, cross, figure_dir / "cross_class_similar.png", "Ближайшие пары разных классов")
    _plot_pairs(readable, data_root, within, figure_dir / "near_duplicates.png", "Ближайшие пары одного класса")
    _plot_extremes(readable, data_root, figure_dir / "anomalies.png")
    _plot_filters(readable, data_root, figure_dir / "filters_preview.png")
    _plot_augmentations(readable, data_root, figure_dir / "augmentations_preview.png")
    write_json(figure_dir / "eda_summary.json", summary)
    return summary


def _plot_class_counts(frame: pd.DataFrame, path: Path) -> None:
    counts = frame["class_name"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [display_name(name) for name in counts.index]
    bars = ax.bar(labels, counts.values, color=["#4C78A8", "#F58518", "#54A24B"])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(int(value)), ha="center", va="bottom")
    ax.set_ylabel("Число изображений")
    ax.set_title("Распределение классов")
    _save(fig, path)


def _plot_sizes(frame: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, group in frame.groupby("class_name"):
        ax.scatter(group["width"], group["height"], s=18, alpha=0.75, label=display_name(name))
    ax.set_xlabel("Ширина, px")
    ax.set_ylabel("Высота, px")
    ax.set_title("Размеры исходных ROI")
    ax.legend()
    _save(fig, path)


def _plot_size_box(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    names = sorted(frame["class_name"].unique())
    labels = [display_name(name) for name in names]
    for axis, column, title in zip(axes, ["width", "height"], ["Ширина", "Высота"]):
        data = [frame.loc[frame["class_name"] == name, column].to_numpy() for name in names]
        axis.boxplot(data, showfliers=True)
        axis.set_xticks(range(1, len(labels) + 1))
        axis.set_xticklabels(labels, rotation=15, ha="right")
        axis.set_title(title)
        axis.set_ylabel("px")
    fig.suptitle("Размер ROI по классам")
    fig.tight_layout()
    _save(fig, path)


def _plot_hist(frame: pd.DataFrame, column: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, group in frame.groupby("class_name"):
        ax.hist(group[column], bins=20, alpha=0.55, label=display_name(name))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Число изображений")
    ax.legend()
    _save(fig, path)


def _plot_examples(frame: pd.DataFrame, root: Path, path: Path, per_class: int) -> None:
    classes = sorted(frame["class_name"].unique())
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 2.1, len(classes) * 2.2))
    for row, name in enumerate(classes):
        subset = frame[frame["class_name"] == name].sort_values("image_id")
        indexes = np.linspace(0, len(subset) - 1, per_class).astype(int)
        chosen = subset.iloc[indexes]
        for column, record in enumerate(chosen.itertuples(index=False)):
            axis = axes[row, column]
            image = read_image(str(root / record.relative_path))
            axis.imshow(image, cmap="gray")
            axis.set_axis_off()
            if column == 0:
                axis.set_title(display_name(name), loc="left", fontsize=10)
    fig.suptitle("Примеры изображений каждого класса")
    _save(fig, path)


def _plot_within_class(frame: pd.DataFrame, root: Path, path: Path) -> None:
    classes = sorted(frame["class_name"].unique())
    fig, axes = plt.subplots(len(classes), 3, figsize=(7.5, len(classes) * 2.3))
    for row, name in enumerate(classes):
        subset = frame[frame["class_name"] == name].copy()
        subset["area"] = subset["width"] * subset["height"]
        picks = [
            subset.loc[subset["area"].idxmin()],
            subset.loc[(subset["area"] - subset["area"].median()).abs().idxmin()],
            subset.loc[subset["area"].idxmax()],
        ]
        for column, record in enumerate(picks):
            axis = axes[row, column]
            axis.imshow(read_image(str(root / record.relative_path)))
            axis.set_axis_off()
            if row == 0:
                axis.set_title(["меньший ROI", "медианный ROI", "больший ROI"][column])
            if column == 0:
                axis.set_ylabel(display_name(name))
    fig.suptitle("Разброс размера и формы внутри класса")
    _save(fig, path)


def _plot_pairs(frame, root, pairs, path, title) -> None:
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(5.5, len(pairs) * 2.1))
    if len(pairs) == 1:
        axes = np.array([axes])
    lookup = frame.set_index("image_id")
    for row, (distance, left, right) in enumerate(pairs):
        for column, image_id in enumerate((left, right)):
            record = lookup.loc[image_id]
            axes[row, column].imshow(read_image(str(root / record.relative_path)))
            axes[row, column].set_axis_off()
            axes[row, column].set_title(
                f"{display_name(record.class_name)}\n{image_id[-8:]}  d={distance}",
                fontsize=8,
            )
    fig.suptitle(title)
    _save(fig, path)


def _plot_extremes(frame: pd.DataFrame, root: Path, path: Path) -> None:
    picks = [
        ("минимальный контраст", frame.loc[frame["contrast_std"].idxmin()]),
        ("максимальный контраст", frame.loc[frame["contrast_std"].idxmax()]),
        ("самый тёмный", frame.loc[frame["brightness_mean"].idxmin()]),
        ("самый светлый", frame.loc[frame["brightness_mean"].idxmax()]),
        ("мин. aspect", frame.loc[frame["aspect_ratio"].idxmin()]),
        ("макс. aspect", frame.loc[frame["aspect_ratio"].idxmax()]),
    ]
    fig, axes = plt.subplots(1, len(picks), figsize=(len(picks) * 2.2, 2.8))
    for axis, (title, record) in zip(axes, picks):
        axis.imshow(read_image(str(root / record.relative_path)))
        axis.set_axis_off()
        axis.set_title(title, fontsize=8)
    fig.suptitle("Края распределений яркости, контраста и формы")
    _save(fig, path)


def _plot_filters(frame: pd.DataFrame, root: Path, path: Path) -> None:
    picks = []
    for name in sorted(frame["class_name"].unique()):
        subset = frame[frame["class_name"] == name]
        picks.append(subset.iloc[len(subset) // 2])
    fig, axes = plt.subplots(len(picks), 4, figsize=(9, len(picks) * 2.2))
    headers = ["исходное", "P1 Gaussian σ=0.7", "P2 CLAHE", "P0 letterbox 224"]
    for row, record in enumerate(picks):
        image = read_image(str(root / record.relative_path))
        panels = [
            image,
            apply_filter(image, "P1"),
            apply_filter(image, "P2"),
            letterbox(image, 224),
        ]
        for column, panel in enumerate(panels):
            axes[row, column].imshow(panel)
            axes[row, column].set_axis_off()
            if row == 0:
                axes[row, column].set_title(headers[column], fontsize=8)
    fig.suptitle("Фильтры и приведение к 224×224 без растяжения пропорций")
    _save(fig, path)


def _plot_augmentations(frame: pd.DataFrame, root: Path, path: Path) -> None:
    from src.augmentations import apply_augmentation
    from src.preprocessing import estimate_fill

    record = frame.iloc[0]
    image = read_image(str(root / record.relative_path))
    fill = estimate_fill(image)
    fig, axes = plt.subplots(2, 4, figsize=(9, 5))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("исходное")
    for column in range(1, 4):
        augmented = apply_augmentation(image, "A1", fill, rng=np.random.default_rng(column))
        axes[0, column].imshow(augmented)
        axes[0, column].set_title(f"A1, seed {column}")
    for column in range(4):
        augmented = apply_augmentation(image, "A2", fill, rng=np.random.default_rng(10 + column))
        axes[1, column].imshow(augmented)
        axes[1, column].set_title(f"A2, seed {10 + column}")
    for axis in axes.ravel():
        axis.set_axis_off()
    fig.suptitle(f"Аугментации, пример {display_name(record.class_name)}")
    _save(fig, path)
