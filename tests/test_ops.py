"""Storage, persistence, resume and recovered aggregates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.persistence import PersistenceError, PersistenceManager, sha256_bytes
from src.recovered import recovered_macro_f1, summarize_rows, write_recovered_summary
from src.resume_manager import ResumeError, ResumeManager
from src.storage import StorageError, StorageManager
from src.utils import write_json


class MemoryPublisher:
    def __init__(self, fail: bool = False, corrupt: bool = False) -> None:
        self.fail = fail
        self.corrupt = corrupt
        self.files: dict[str, bytes] = {}

    def publish(self, folder: Path, message: str) -> str:
        if self.fail:
            raise RuntimeError("network down")
        stored = {}
        for path in folder.rglob("*"):
            if path.is_file() and path.name != "dataset-metadata.json":
                stored[path.relative_to(folder).as_posix()] = path.read_bytes()
        if self.corrupt:
            stored["probe.txt"] = b"corrupt"
        self.files = stored
        return "2"

    def fetch(self, version: str, relative_path: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.files[relative_path])


def _completed(root: Path, name: str, experiment: str = "E05", fold: int = 0) -> None:
    metrics = {
        "status": "completed",
        "experiment_id": experiment,
        "fold": fold,
        "seed": 42,
        "eval_split": "cv_val",
        "macro_f1": 0.5,
        "architecture": "resnet18",
        "pretrained": True,
        "finetune_strategy": "full",
        "preprocessing": "P0",
        "augmentation": "A1",
        "imbalance_strategy": "I1",
        "batch_size": 16,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "max_epochs": 30,
        "patience": 7,
        "image_size": 224,
        "protocol_sha256": "p",
        "split_sha256": "s",
        "code_sha256": "c",
        "data_sha256": "d",
        "focal_gamma": 2.0,
        "amp": True,
    }
    write_json(root / "artifacts" / "metrics" / name / "metrics.json", metrics)
    prediction = root / "artifacts" / "predictions" / f"{name}.csv"
    prediction.parent.mkdir(parents=True, exist_ok=True)
    prediction.write_text("image_id,y_true,y_pred\n1,1,1\n", encoding="utf-8")


def test_atomic_json_replaces_the_destination(tmp_path: Path):
    path = tmp_path / "metrics.json"
    write_json(path, {"status": "running"})
    write_json(path, {"status": "completed"})
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "completed"
    assert list(tmp_path.glob("*.tmp")) == []


def test_cleanup_keeps_research_and_drops_only_acked_resume(tmp_path: Path):
    root = tmp_path / "out"
    run = root / "artifacts" / "checkpoints" / "E05_fold0_seed42_cv_val_amp"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"weights")
    (run / "last.pt").write_bytes(b"resume")
    _completed(root, "E05_fold0_seed42_cv_val_amp")
    active = root / "artifacts" / "checkpoints" / "E07_fold0_seed42_cv_val_amp"
    active.mkdir(parents=True)
    (active / "last.pt").write_bytes(b"active")
    write_json(root / "artifacts" / "metrics" / active.name / "metrics.json", {"status": "running"})
    storage = StorageManager(root, min_free_bytes=1, target_bytes=10**12)
    assert storage.cleanup(dry_run=True) == []
    assert (run / "last.pt").is_file()
    storage.mark_persisted(run.name, "abc", "2")
    planned = storage.cleanup(dry_run=True)
    assert [Path(item["path"]).name for item in planned] == ["last.pt"]
    storage.cleanup(dry_run=False)
    assert not (run / "last.pt").exists()
    assert (run / "best.pt").is_file()
    assert (active / "last.pt").is_file()
    assert (root / "artifacts" / "metrics" / "E05_fold0_seed42_cv_val_amp" / "metrics.json").is_file()
    assert storage.log_path.is_file()


def test_low_disk_blocks_a_new_experiment(tmp_path: Path):
    storage = StorageManager(tmp_path, min_free_bytes=10**18)
    with pytest.raises(StorageError):
        storage.ensure_capacity(dry_run=True)


def test_duplicate_archives_keep_the_newest(tmp_path: Path):
    export = tmp_path / "export"
    export.mkdir()
    older = export / "old.zip"
    newer = export / "plankton_results.zip"
    older.write_bytes(b"old")
    newer.write_bytes(b"new")
    storage = StorageManager(tmp_path, min_free_bytes=1)
    names = {Path(item["path"]).name for item in storage.cleanup(dry_run=True)}
    assert names == {"old.zip"}


def test_publish_verifies_checksum_and_keeps_local_on_failure(tmp_path: Path):
    _completed(tmp_path, "E05_fold0_seed42_cv_val_amp")
    manager = PersistenceManager(tmp_path, MemoryPublisher())
    state = manager.publish_and_verify("probe", extra={"probe.txt": b"ok"})
    assert state["confirmed"] is True
    assert manager.confirmed()
    broken = PersistenceManager(tmp_path, MemoryPublisher(corrupt=True))
    with pytest.raises(PersistenceError):
        broken.publish_and_verify("probe", extra={"probe.txt": b"ok"})
    assert (tmp_path / "artifacts" / "metrics" / "E05_fold0_seed42_cv_val_amp" / "metrics.json").is_file()
    offline = PersistenceManager(tmp_path, MemoryPublisher(fail=True))
    with pytest.raises(PersistenceError):
        offline.publish_and_verify("probe", retries=1)


def test_manifest_detects_a_changed_file(tmp_path: Path):
    _completed(tmp_path, "E05_fold0_seed42_cv_val_amp")
    manager = PersistenceManager(tmp_path, MemoryPublisher())
    manifest = manager.build_bundle(tmp_path / "bundle")
    manifest_path = tmp_path / "bundle" / "manifest.json"
    report = ResumeManager(tmp_path / "bundle").verify_manifest(manifest_path)
    assert report["ok"]
    (tmp_path / "bundle" / "records.zip").write_bytes(b"changed")
    damaged = ResumeManager(tmp_path / "bundle").verify_manifest(manifest_path)
    assert not damaged["ok"]
    assert damaged["mismatched"]
    with pytest.raises(ResumeError):
        ResumeManager(tmp_path).verify_manifest(tmp_path / "missing.json")
    del manifest


def test_resume_does_not_treat_a_directory_as_completed(tmp_path: Path):
    folder = tmp_path / "artifacts" / "checkpoints" / "E09_fold1_seed42_cv_val_amp"
    folder.mkdir(parents=True)
    (folder / "last.pt").write_bytes(b"partial")
    write_json(tmp_path / "artifacts" / "metrics" / folder.name / "metrics.json", {"status": "running", "experiment_id": "E09", "fold": 1, "seed": 42, "eval_split": "cv_val"})
    rows = ResumeManager(tmp_path).inspect()
    assert rows[0]["status"] == "interrupted"
    assert rows[0]["status"] != "completed"
    planned = [{"experiment_id": "E09", "fold": 1, "seed": 42, "eval_split": "cv_val"}]
    assert ResumeManager(tmp_path).next_pending(planned)["experiment_id"] == "E09"


def test_recovered_aggregate_is_used_only_for_selection(tmp_path: Path, monkeypatch):
    rows = [
        {"experiment_id": "E05", "status": "completed", "eval_split": "cv_val", "macro_f1": 0.2, "accuracy": 0.5, "balanced_accuracy": 0.4, "macro_precision": 0.3, "macro_recall": 0.4, "weighted_f1": 0.5},
        {"experiment_id": "E05", "status": "completed", "eval_split": "cv_val", "macro_f1": 0.4, "accuracy": 0.5, "balanced_accuracy": 0.4, "macro_precision": 0.3, "macro_recall": 0.4, "weighted_f1": 0.5},
    ]
    summary = summarize_rows(rows, status="recovered_from_actual_run_output", source="session log")
    write_recovered_summary(tmp_path / "artifacts" / "recovered" / "stage_A_summary.csv", summary)
    monkeypatch.setenv("PLANKTON_OUT", str(tmp_path))
    assert recovered_macro_f1(tmp_path, "E05") == pytest.approx(0.3)
    from src.experiments import mean_macro_f1

    assert mean_macro_f1([], "E05") == pytest.approx(0.3)
    frame = pd.read_csv(tmp_path / "artifacts" / "recovered" / "stage_A_summary.csv")
    assert "confusion_matrix" not in frame.columns
    assert not (tmp_path / "artifacts" / "checkpoints").exists()


def test_duplicate_config_is_not_trained_again(tmp_path: Path, monkeypatch):
    from src.experiments import IDENTITY_KEYS, find_reusable

    monkeypatch.setenv("PLANKTON_OUT", str(tmp_path))
    name = "E05_fold0_seed42_cv_val_amp"
    _completed(tmp_path, name)
    row = json.loads((tmp_path / "artifacts" / "metrics" / name / "metrics.json").read_text(encoding="utf-8"))
    for key in IDENTITY_KEYS:
        row.setdefault(key, "v")
    same = dict(row)
    assert find_reusable(same, [row], require_artifacts=True)["experiment_id"] == "E05"
    (tmp_path / "artifacts" / "predictions" / f"{name}.csv").unlink()
    assert find_reusable(same, [row], require_artifacts=True) is None


def test_probe_digest_helper():
    assert len(sha256_bytes(b"ok")) == 64


def test_restore_rejects_a_damaged_backup(tmp_path: Path):
    source = tmp_path / "backup"
    (source / "artifacts").mkdir(parents=True)
    payload = b"metric"
    (source / "artifacts" / "note.txt").write_bytes(payload)
    manifest = {"files": [{"path": "artifacts/note.txt", "sha256": sha256_bytes(payload)}]}
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    restored = ResumeManager(tmp_path / "out").restore_tree(source)
    assert restored["restored"] == 1
    (source / "artifacts" / "note.txt").write_bytes(b"bad")
    with pytest.raises(ResumeError):
        ResumeManager(tmp_path / "out2").restore_tree(source)
