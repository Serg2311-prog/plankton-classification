"""Checks for the final analytical revision. They do not train models."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import f1_score

from scripts.make_release import assemble
from src.data import split_frame
from src.experiments import code_sha256
from src.lineage import index_results, physical_source
from src.recovered import TRAINING_FILES, training_modules_sha256
from src.utils import get_root

ROOT = get_root()


def test_real_reused_row_resolves_to_one_completed_run():
    frame = pd.read_csv(ROOT / "reports" / "experiment_results.csv")
    indexed = index_results(frame.to_dict(orient="records"))
    citations = frame[frame["status"] == "skipped_duplicate"]
    assert len(citations) == 20
    sources = set()
    for record in citations.to_dict(orient="records"):
        source = physical_source(record, indexed)
        assert source["status"] == "completed"
        assert float(source["macro_f1"]) == float(record["macro_f1"])
        sources.add((source["experiment_id"], int(source["fold"]), int(source["seed"])))
    assert len(sources) < len(citations)


def test_derived_summary_keeps_seed42_separate_from_reused_rows():
    summary = pd.read_csv(ROOT / "reports" / "derived" / "configuration_means_seed42.csv")
    selected = summary[summary["experiment_id"] == "E20T3"].iloc[0]
    assert selected["macro_f1_mean"] == pytest.approx(0.9719147191471915)
    assert int(selected["n_reused_rows"]) == 4
    assert int(selected["n_physical_runs"]) == 4
    assert "E13_fold0_seed42_cv_val_amp" in selected["physical_runs"]


def test_every_development_fold_is_disjoint_from_confirmation():
    assignments = pd.read_csv(ROOT / "data" / "splits" / "assignments.csv")
    assert assignments.groupby("group_id")["fold"].nunique().max() == 1
    for fold in range(4):
        train = split_frame(assignments, fold, "train_dev")
        validation = split_frame(assignments, fold, "val_dev")
        confirmation = split_frame(assignments, fold, "confirmation")
        assert set(train["image_id"]).isdisjoint(validation["image_id"])
        assert set(train["image_id"]).isdisjoint(confirmation["image_id"])
        assert set(validation["image_id"]).isdisjoint(confirmation["image_id"])


def test_recorded_macro_f1_matches_prediction_files():
    frame = pd.read_csv(ROOT / "reports" / "experiment_results.csv")
    row = frame[(frame["experiment_id"] == "E13") & (frame["fold"] == 2) & (frame["seed"] == 42)].iloc[0]
    predictions = pd.read_csv(ROOT / "artifacts" / "predictions" / "E13_fold2_seed42_cv_val_amp.csv")
    score = f1_score(
        predictions["y_true"],
        predictions["y_pred"],
        average="macro",
        labels=[0, 1, 2],
        zero_division=0,
    )
    assert score == pytest.approx(float(row["macro_f1"]))


def test_referenced_figures_exist():
    required = [
        "examples_by_class.png",
        "filters_preview.png",
        "augmentations_preview.png",
        "morphology_preview.png",
        "block_A_models.png",
        "block_F_recipe.png",
        "oof_confusion_selected.png",
        "error_grid.png",
        "gradcam_e13_fold2.png",
        "pca_e13_fold2.png",
        "gradcam_confirmation.png",
        "gpu_benchmark.png",
        "diagnostic_overfit.png",
    ]
    for name in required:
        assert (ROOT / "artifacts" / "figures" / name).is_file(), name
    assert not (ROOT / "artifacts" / "figures" / "block_F_transfer.png").exists()


def test_final_notebook_has_ids_outputs_and_no_stale_claims():
    notebook = json.loads((ROOT / "notebooks" / "plankton_classification_final.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    identifiers = [cell["id"] for cell in notebook["cells"]]
    assert len(identifiers) == len(set(identifiers))
    text = json.dumps(notebook, ensure_ascii=False)
    assert "block_F_transfer.png" not in text
    assert "22–24" not in text
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell["execution_count"]
        assert all(output.get("name") != "stderr" for output in cell["outputs"])
        ast.parse("".join(cell["source"]))


def test_release_builder_does_not_replace_an_existing_directory(tmp_path: Path):
    destination = tmp_path / "release"
    destination.mkdir()
    (destination / "keep.txt").write_text("stay", encoding="utf-8")
    archive = tmp_path / "release.zip"
    archive.write_bytes(b"PK unchanged")
    with pytest.raises(FileExistsError):
        assemble(ROOT, destination, archive)
    assert (destination / "keep.txt").read_text(encoding="utf-8") == "stay"
    assert archive.read_bytes() == b"PK unchanged"


def test_release_builder_writes_a_checked_archive(tmp_path: Path):
    destination = tmp_path / "public"
    archive = tmp_path / "public.zip"
    summary = assemble(ROOT, destination, archive)
    assert summary["files"] > 50
    assert not any(path.suffix == ".pt" for path in destination.rglob("*"))
    assert not (destination / "data" / "raw").exists()
    assert not (destination / "PROJECT_PLAN.md").exists()
    assert not (destination / "reports" / "progress_journal.md").exists()
    assert (destination / ".gitignore").is_file()
    assert (destination / "notebooks" / "plankton_classification_final.ipynb").is_file()
    with pytest.raises(FileExistsError):
        assemble(ROOT, destination, archive)
    assert (destination / "README.md").is_file()


def test_training_modules_remain_separate_from_the_analysis_hash():
    assert training_modules_sha256(ROOT) == "8d47980cc5abab8e15bdc84c949b0288fd566597b7acf4a91379e7fcfb39174e"
    assert code_sha256() != "86704186af9a"
    for relative in TRAINING_FILES:
        assert (ROOT / relative).is_file()
