"""Read-only audit of the image collection, labels, and group split.

Writes reports/phase1_data_audit.json. Does not modify images or assignments.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image

from src.data import pixel_sha256, split_frame
from src.preprocessing import ImageTransform, image_properties
from src.utils import get_root


def main() -> None:
    root = get_root()
    raw = root / "data" / "raw"
    manifest = pd.read_csv(root / "data" / "manifest.csv")
    assignments = pd.read_csv(root / "data" / "splits" / "assignments.csv")
    near = pd.read_csv(root / "data" / "splits" / "near_pairs.csv")

    missing = []
    mode_counts: Counter[str] = Counter()
    bit_counts: Counter[str] = Counter()
    unreadable = []
    hash_mismatch = []
    size_mismatch = []
    label_mismatch = []
    blank = 0
    widths = []
    heights = []
    for row in manifest.itertuples(index=False):
        path = raw / row.relative_path
        folder = path.parent.name
        if folder != row.class_name:
            label_mismatch.append(row.image_id)
        if not path.is_file():
            missing.append(row.image_id)
            continue
        try:
            props = image_properties(str(path))
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:  # noqa: BLE001 — audit records the failure
            unreadable.append({"image_id": row.image_id, "error": str(exc)})
            continue
        mode_counts[str(props["mode"])] += 1
        bit_counts[str(props["bit_depth"])] += 1
        widths.append(props["width"])
        heights.append(props["height"])
        digest = pixel_sha256(props["gray"])
        if digest != row.pixel_sha256:
            hash_mismatch.append(row.image_id)
        if int(props["width"]) != int(row.width) or int(props["height"]) != int(row.height):
            size_mismatch.append(row.image_id)
        gray = props["gray"]
        if int(gray.std()) == 0:
            blank += 1

    merged = assignments.merge(
        manifest[["image_id", "class_name", "label", "pixel_sha256", "sample_id"]],
        on="image_id",
        suffixes=("_assignment", "_manifest"),
    )
    class_conflict = int((merged["class_name_assignment"] != merged["class_name_manifest"]).sum())
    label_conflict = int((merged["label_assignment"] != merged["label_manifest"]).sum())
    group_folds = assignments.groupby("group_id")["fold"].nunique()
    sample_folds = manifest.groupby("sample_id").size()
    exact_dup_groups = int((manifest.groupby("pixel_sha256").size() > 1).sum())

    dev_overlap = {}
    for fold in range(4):
        train_ids = set(split_frame(assignments, fold, "train_dev")["image_id"])
        val_ids = set(split_frame(assignments, fold, "val_dev")["image_id"])
        confirm_ids = set(split_frame(assignments, fold, "confirmation")["image_id"])
        dev_overlap[str(fold)] = {
            "train": len(train_ids),
            "val": len(val_ids),
            "train_val_intersection": len(train_ids & val_ids),
            "train_confirmation_intersection": len(train_ids & confirm_ids),
            "val_confirmation_intersection": len(val_ids & confirm_ids),
            "train_folds": sorted(split_frame(assignments, fold, "train_dev")["fold"].unique().tolist()),
        }

    sample = manifest.iloc[0]
    image = image_properties(str(raw / sample.relative_path))["gray"]
    rgb = np.stack([image, image, image], axis=-1)
    np.random.seed(0)
    train_tensor = ImageTransform(224, "P0", "A2", train=True)(rgb)
    val_tensor = ImageTransform(224, "P0", "A2", train=False)(rgb)
    val_again = ImageTransform(224, "P0", "A2", train=False)(rgb)

    payload = {
        "manifest_rows": int(len(manifest)),
        "assignment_rows": int(len(assignments)),
        "png_files_checked": int(len(manifest) - len(missing)),
        "missing_files": missing,
        "unreadable": unreadable,
        "modes": dict(mode_counts),
        "bit_depths": dict(bit_counts),
        "pixel_hash_mismatches": hash_mismatch,
        "size_mismatches": size_mismatch,
        "folder_label_mismatches": label_mismatch,
        "assignment_manifest_class_conflicts": class_conflict,
        "assignment_manifest_label_conflicts": label_conflict,
        "blank_images": blank,
        "exact_pixel_duplicate_groups": exact_dup_groups,
        "class_counts": manifest["class_name"].value_counts().to_dict(),
        "imbalance_ratio": float(manifest["class_name"].value_counts().max() / manifest["class_name"].value_counts().min()),
        "width": {"min": int(min(widths)), "max": int(max(widths)), "median": float(np.median(widths))},
        "height": {"min": int(min(heights)), "max": int(max(heights)), "median": float(np.median(heights))},
        "sample_ids": int(manifest["sample_id"].nunique()),
        "groups": int(assignments["group_id"].nunique()),
        "groups_in_more_than_one_fold": int((group_folds > 1).sum()),
        "max_images_in_sample": int(sample_folds.max()),
        "fold_sizes": assignments["fold"].value_counts().sort_index().to_dict(),
        "fold_class_counts": pd.crosstab(assignments["fold"], assignments["class_name"]).to_dict(),
        "near_pairs": int(len(near)),
        "near_merged": int(near["merged"].sum()),
        "near_cross_class": int((~near["same_class"]).sum()),
        "cross_class_merged": int(((~near["same_class"]) & near["merged"]).sum()),
        "split_intersections": dev_overlap,
        "validation_transform_is_deterministic": bool(np.array_equal(val_tensor.numpy(), val_again.numpy())),
        "validation_ignores_requested_augmentation": bool(np.array_equal(val_tensor.numpy(), ImageTransform(224, "P0", "A0", train=False)(rgb).numpy())),
        "train_augmentation_changes_tensor": bool(not np.array_equal(train_tensor.numpy(), val_tensor.numpy())),
    }
    # crosstab dict keys may be numpy; convert via json default in write
    destination = root / "reports" / "phase1_data_audit.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in [
        "manifest_rows", "missing_files", "unreadable", "modes", "bit_depths",
        "pixel_hash_mismatches", "size_mismatches", "folder_label_mismatches",
        "assignment_manifest_class_conflicts", "blank_images", "exact_pixel_duplicate_groups",
        "class_counts", "imbalance_ratio", "width", "height", "sample_ids", "groups",
        "groups_in_more_than_one_fold", "near_merged", "near_cross_class", "cross_class_merged",
        "validation_transform_is_deterministic", "validation_ignores_requested_augmentation",
        "train_augmentation_changes_tensor",
    ]}, ensure_ascii=False, indent=2))
    print("split", json.dumps(dev_overlap, ensure_ascii=False))


if __name__ == "__main__":
    main()
