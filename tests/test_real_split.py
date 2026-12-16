"""Checks on the real, already built assignment file."""

from pathlib import Path

import pandas as pd
import pytest

ASSIGNMENTS = Path(__file__).resolve().parents[1] / "data" / "splits" / "assignments.csv"


@pytest.mark.skipif(not ASSIGNMENTS.exists(), reason="splits have not been built")
def test_real_split_has_no_leakage_and_covers_classes():
    frame = pd.read_csv(ASSIGNMENTS)
    assert set(frame["class_name"]) == {"Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"}
    assert frame["image_id"].is_unique
    assert frame.groupby("group_id")["fold"].nunique().max() == 1
    for fold, group in frame.groupby("fold"):
        del fold
        assert set(group["class_name"]) == {"Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"}
    folds = set(frame["fold"])
    for left in folds:
        for right in folds:
            if left >= right:
                continue
            shared_images = set(frame.loc[frame["fold"] == left, "image_id"]) & set(
                frame.loc[frame["fold"] == right, "image_id"]
            )
            shared_groups = set(frame.loc[frame["fold"] == left, "group_id"]) & set(
                frame.loc[frame["fold"] == right, "group_id"]
            )
            assert not shared_images
            assert not shared_groups
    # A perceptual-hash chain must not collapse a large part of the dataset.
    assert int(frame.groupby("group_id").size().max()) <= 50
