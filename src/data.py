"""Manifest, duplicate groups, leakage-safe splits, and the image dataset."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.preprocessing import ImageTransform, image_properties
from src.utils import load_protocol, seed_worker

IFCB_RE = re.compile(r"^(IFCB\d+)_(\d{4})_(\d{3})_(\d{6})_(\d+)$", re.IGNORECASE)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pixel_sha256(gray: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(f"{gray.shape[0]}x{gray.shape[1]}".encode())
    digest.update(np.ascontiguousarray(gray).tobytes())
    return digest.hexdigest()


def dhash_uint(gray: np.ndarray, hash_size: int = 8) -> int:
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for bit in diff.astype(np.uint8).ravel():
        bits = (bits << 1) | int(bit)
    return int(bits)


def hamming(left: int, right: int) -> int:
    return (int(left) ^ int(right)).bit_count()


def parse_sample(stem: str) -> dict[str, object]:
    match = IFCB_RE.match(stem)
    if not match:
        return {
            "sample_id": stem,
            "instrument": None,
            "year": None,
            "day_of_year": None,
            "sample_time": None,
            "roi_id": None,
        }
    instrument, year, day_of_year, sample_time, roi_id = match.groups()
    return {
        "sample_id": f"{instrument}_{year}_{day_of_year}_{sample_time}",
        "instrument": instrument,
        "year": int(year),
        "day_of_year": int(day_of_year),
        "sample_time": sample_time,
        "roi_id": roi_id,
    }


def discover_images(raw_root: Path) -> list[Path]:
    files = [
        path
        for path in raw_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".png" and path.name != ".DS_Store"
    ]
    return sorted(files, key=lambda path: path.as_posix().lower())


def data_fingerprint(raw_root: Path) -> dict[str, object]:
    files = discover_images(raw_root)
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(raw_root).as_posix().encode())
        digest.update(str(path.stat().st_size).encode())
    return {"sha256": digest.hexdigest(), "n_files": len(files)}


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def build_manifest(raw_root: Path) -> pd.DataFrame:
    files = discover_images(raw_root)
    if not files:
        raise FileNotFoundError(f"No PNG images under {raw_root}")
    class_names = sorted({path.parent.name for path in files})
    label_map = {name: index for index, name in enumerate(class_names)}
    rows = []
    for path in files:
        relative = path.relative_to(raw_root).as_posix()
        class_name = path.parent.name
        row = {
            "image_id": path.stem,
            "relative_path": relative,
            "class_name": class_name,
            "label": label_map[class_name],
            "filename": path.name,
            "is_readable": False,
            "read_error": None,
        }
        row.update(parse_sample(path.stem))
        try:
            props = image_properties(str(path))
            gray = props.pop("gray")
            brightness = float(gray.mean())
            contrast = float(gray.std())
            robust = float(np.percentile(gray, 95) - np.percentile(gray, 5))
            row.update(
                {
                    "width": props["width"],
                    "height": props["height"],
                    "aspect_ratio": float(props["width"] / props["height"]),
                    "mode": props["mode"],
                    "channels": props["channels"],
                    "bit_depth": props["bit_depth"],
                    "file_bytes": int(path.stat().st_size),
                    "file_sha256": file_sha256(path),
                    "pixel_sha256": pixel_sha256(gray),
                    "dhash": f"{dhash_uint(gray):016x}",
                    "brightness_mean": brightness,
                    "contrast_std": contrast,
                    "contrast_robust": robust,
                    "is_near_blank": bool(contrast < 5 or brightness < 5 or brightness > 250),
                    "is_low_contrast": bool(contrast < 10),
                    "is_readable": True,
                }
            )
        except Exception as exc:  # corrupt files are recorded, not silently dropped
            row["read_error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    manifest = pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)
    if manifest["image_id"].duplicated().any():
        raise ValueError("image_id values are not unique")
    return manifest


def assign_groups(
    manifest: pd.DataFrame,
    merge_hamming: int,
    review_hamming: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge exact duplicates and very close perceptual hashes into one group.

    Cross-class near-duplicates are merged as well, so the two copies cannot
    land in different splits, and they are listed in the conflict table.
    """
    frame = manifest.copy()
    readable = frame[frame["is_readable"]].reset_index(drop=True)
    union = _UnionFind()
    for sample_id in readable["sample_id"].astype(str):
        union.find(sample_id)
    for pixel_hash, group in readable.groupby("pixel_sha256"):
        del pixel_hash
        if len(group) < 2:
            continue
        anchor = str(group.iloc[0]["sample_id"])
        for sample_id in group["sample_id"].astype(str):
            union.union(anchor, sample_id)
    hashes = [int(value, 16) for value in readable["dhash"]]
    samples = readable["sample_id"].astype(str).tolist()
    classes = readable["class_name"].tolist()
    image_ids = readable["image_id"].tolist()
    conflicts = []
    for left in range(len(readable)):
        for right in range(left + 1, len(readable)):
            distance = hamming(hashes[left], hashes[right])
            if distance > review_hamming:
                continue
            record = {
                "image_id_a": image_ids[left],
                "image_id_b": image_ids[right],
                "class_a": classes[left],
                "class_b": classes[right],
                "hamming": distance,
                "same_class": classes[left] == classes[right],
                "merged": distance <= merge_hamming,
            }
            if distance <= merge_hamming:
                union.union(samples[left], samples[right])
            if classes[left] != classes[right]:
                conflicts.append(record)
            elif distance <= review_hamming:
                conflicts.append(record)
    frame["group_id"] = frame["sample_id"].astype(str).map(lambda value: union.find(value))
    conflict_frame = pd.DataFrame(conflicts)
    return frame, conflict_frame


def make_assignments(
    manifest: pd.DataFrame,
    n_splits: int,
    merge_hamming: int,
    review_hamming: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    grouped, conflicts = assign_groups(manifest, merge_hamming, review_hamming)
    readable = grouped[grouped["is_readable"]].copy()
    class_counts = readable.groupby("class_name").size().sort_values()
    rarity = list(class_counts.index)
    rarity_rank = {name: index for index, name in enumerate(rarity)}
    groups: dict[str, dict] = {}
    for row in readable.itertuples(index=False):
        bucket = groups.setdefault(
            row.group_id,
            {"group_id": row.group_id, "counts": Counter(), "n": 0},
        )
        bucket["counts"][row.class_name] += 1
        bucket["n"] += 1
    for bucket in groups.values():
        present = [name for name in rarity if bucket["counts"][name] > 0]
        bucket["strat_label"] = present[0]
    ordered = sorted(
        groups.values(),
        key=lambda bucket: (
            rarity_rank[bucket["strat_label"]],
            -bucket["counts"][bucket["strat_label"]],
            -bucket["n"],
            bucket["group_id"],
        ),
    )
    fold_counts = [Counter() for _ in range(n_splits)]
    group_fold: dict[str, int] = {}
    for bucket in ordered:
        label = bucket["strat_label"]

        def score(fold_index: int, label: str = label) -> tuple[int, int, int]:
            return (
                fold_counts[fold_index][label],
                sum(fold_counts[fold_index].values()),
                fold_index,
            )

        chosen = min(range(n_splits), key=score)
        group_fold[bucket["group_id"]] = chosen
        fold_counts[chosen].update(bucket["counts"])
    readable["fold"] = readable["group_id"].map(group_fold)
    missing = []
    for fold in range(n_splits):
        present = set(readable.loc[readable["fold"] == fold, "class_name"])
        absent = [name for name in rarity if name not in present]
        if absent:
            missing.append({"fold": fold, "absent": absent})
    if missing:
        raise RuntimeError(f"Split left a fold without a class: {missing}")
    # No group id may appear in two folds.
    fold_per_group = readable.groupby("group_id")["fold"].nunique()
    if int(fold_per_group.max()) != 1:
        raise RuntimeError("A group was assigned to more than one fold")
    summary = {
        "n_splits": n_splits,
        "class_counts": {name: int(count) for name, count in class_counts.items()},
        "imbalance_ratio": float(class_counts.max() / class_counts.min()),
        "fold_class_counts": [
            {name: int(fold_counts[fold][name]) for name in rarity} for fold in range(n_splits)
        ],
        "fold_sizes": [int(sum(fold_counts[fold].values())) for fold in range(n_splits)],
        "n_groups": len(groups),
        "merge_hamming": merge_hamming,
        "review_hamming": review_hamming,
        "n_conflict_rows": int(len(conflicts)),
    }
    columns = [
        "image_id",
        "relative_path",
        "class_name",
        "label",
        "sample_id",
        "group_id",
        "fold",
        "width",
        "height",
        "aspect_ratio",
        "brightness_mean",
        "contrast_std",
        "pixel_sha256",
        "dhash",
    ]
    return readable[columns].sort_values(["fold", "image_id"]).reset_index(drop=True), conflicts, summary


class PlanktonDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        data_root: Path,
        image_size: int,
        preprocessing: str,
        augmentation: str,
        train: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.transform = ImageTransform(
            image_size=image_size,
            preprocessing=preprocessing,
            augmentation=augmentation,
            train=train,
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        from src.preprocessing import read_image

        row = self.frame.iloc[index]
        path = self.data_root / row.relative_path
        image = read_image(str(path))
        tensor = self.transform(image)
        return tensor, int(row.label), row.image_id


def split_frame(assignments: pd.DataFrame, fold: int, mode: str) -> pd.DataFrame:
    """mode is 'train_dev', 'val_dev', or 'confirmation'."""
    protocol = load_protocol()
    dev_folds = set(int(value) for value in protocol["dev_folds"])
    confirmation = int(protocol["confirmation_fold"])
    if mode == "val_dev":
        subset = assignments[assignments["fold"] == fold]
    elif mode == "train_dev":
        subset = assignments[assignments["fold"].isin(dev_folds - {fold})]
    elif mode == "train_final":
        subset = assignments[assignments["fold"].isin(dev_folds)]
    elif mode == "confirmation":
        subset = assignments[assignments["fold"] == confirmation]
    else:
        raise KeyError(mode)
    if subset.empty:
        raise ValueError(f"Empty split for fold={fold} mode={mode}")
    return subset.reset_index(drop=True)


def make_loader(
    frame: pd.DataFrame,
    data_root: Path,
    image_size: int,
    preprocessing: str,
    augmentation: str,
    train: bool,
    batch_size: int,
    seed: int,
    sample_weights: np.ndarray | None = None,
    num_workers: int = 0,
) -> DataLoader:
    dataset = PlanktonDataset(
        frame,
        data_root=data_root,
        image_size=image_size,
        preprocessing=preprocessing,
        augmentation=augmentation if train else "A0",
        train=train,
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    sampler = None
    shuffle = bool(train)
    if train and sample_weights is not None:
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=None if sampler is not None else generator,
        drop_last=False,
    )
