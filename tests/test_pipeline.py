"""Unit tests for the training pipeline. They do not need the real dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from scripts.download_data import safe_png_target
from src.augmentations import apply_augmentation
from src.data import PlanktonDataset, make_assignments
from src.evaluation import compute_metrics, grouped_bootstrap_macro_f1
from src.losses import FocalLoss, build_criterion, class_weights
from src.models import (
    PlanktonResNet,
    apply_freeze,
    apply_train_mode,
    build_model,
    estimate_macs,
    parameter_summary,
)
from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_filter,
    estimate_fill,
    letterbox,
    read_image,
    to_normalized_tensor,
)
from src.training import EarlyStopping


def test_class_weights_formula():
    labels = np.array([0] * 75 + [1] * 25)
    weights = class_weights(labels, 2)
    assert weights[0] == pytest.approx(100 / (2 * 75))
    assert weights[1] == pytest.approx(100 / (2 * 25))


def test_imbalance_strategies_are_not_combined():
    labels = np.array([0, 0, 0, 1])
    criterion, sampler, weights = build_criterion("I1", labels, 2)
    assert sampler is None and weights is not None
    assert isinstance(criterion, nn.CrossEntropyLoss)
    criterion, sampler, weights = build_criterion("I2", labels, 2)
    assert sampler is not None and weights is None
    assert criterion.weight is None
    criterion, sampler, weights = build_criterion("I3", labels, 2)
    assert isinstance(criterion, FocalLoss)
    assert sampler is None and weights is not None


def test_focal_loss_is_finite():
    loss_fn = FocalLoss(gamma=2.0, weight=torch.tensor([0.5, 2.0]))
    logits = torch.randn(6, 2, requires_grad=True)
    target = torch.tensor([0, 1, 0, 1, 1, 0])
    loss = loss_fn(logits, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_letterbox_preserves_aspect_and_channels():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[10:40, 20:80] = 200
    boxed = letterbox(image, 224, fill=(1, 2, 3))
    assert boxed.shape == (224, 224, 3)
    content = np.where(np.any(boxed != np.array([1, 2, 3]), axis=2))
    height = content[0].max() - content[0].min() + 1
    width = content[1].max() - content[1].min() + 1
    assert width / height == pytest.approx(2.0, rel=0.05)


def test_filters_keep_shape_and_p0_is_identity():
    image = np.random.default_rng(0).integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
    assert np.array_equal(apply_filter(image, "P0"), image)
    for name in ("P1", "P2", "P3"):
        filtered = apply_filter(image, name)
        assert filtered.shape == image.shape
        assert filtered.dtype == np.uint8


def test_grayscale_is_repeated_to_three_channels(tmp_path: Path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((12, 16), 40, dtype=np.uint8), mode="L").save(path)
    rgb = read_image(str(path))
    assert rgb.shape == (12, 16, 3)
    assert np.array_equal(rgb[:, :, 0], rgb[:, :, 1])


def test_corrupt_image_is_rejected(tmp_path: Path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    with pytest.raises(Exception):
        read_image(str(path))


def test_normalization_matches_imagenet_constants():
    transforms = ResNet18_Weights.IMAGENET1K_V1.transforms()
    assert tuple(transforms.mean) == IMAGENET_MEAN
    assert tuple(transforms.std) == IMAGENET_STD
    image = np.full((4, 4, 3), 255, dtype=np.uint8)
    tensor = to_normalized_tensor(image)
    expected = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert tensor.shape == (3, 4, 4)
    assert float(tensor[0, 0, 0]) == pytest.approx(expected, rel=1e-5)


def test_validation_transform_is_deterministic(tmp_path: Path):
    image = np.random.default_rng(1).integers(0, 255, size=(30, 40, 3), dtype=np.uint8)
    path = tmp_path / "cls" / "a.png"
    path.parent.mkdir()
    Image.fromarray(image).save(path)
    frame = pd.DataFrame(
        [{"relative_path": "a.png", "label": 0, "image_id": "a"}]
    )
    dataset = PlanktonDataset(frame, path.parent, 64, "P0", "A2", train=False)
    first, label, image_id = dataset[0]
    second, _, _ = dataset[0]
    assert label == 0 and image_id == "a"
    assert torch.equal(first, second)
    changed = False
    train_set = PlanktonDataset(frame, path.parent, 64, "P0", "A2", train=True)
    reference = train_set[0][0]
    for _ in range(12):
        if not torch.equal(reference, train_set[0][0]):
            changed = True
            break
    assert changed


def test_augmentation_does_not_run_for_a0():
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    fill = estimate_fill(image)
    output = apply_augmentation(image, "A0", fill, rng=np.random.default_rng(0))
    assert np.array_equal(output, image)


def test_plankton_resnet_forward_and_backward():
    model = PlanktonResNet(num_classes=3, dropout=0.0)
    images = torch.randn(2, 3, 64, 64)
    logits = model(images)
    assert logits.shape == (2, 3)
    loss = logits.sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert parameter_summary(model)["trainable"] > 0
    assert estimate_macs(model, 64) > 0


def test_freeze_policies_and_batchnorm():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    apply_freeze(model, "feature_extraction")
    assert model.fc.weight.requires_grad
    assert not model.conv1.weight.requires_grad
    apply_freeze(model, "partial")
    assert model.layer4[0].conv1.weight.requires_grad
    assert not model.layer3[0].conv1.weight.requires_grad
    apply_freeze(model, "full")
    counts = {}
    for strategy in ("feature_extraction", "partial", "full"):
        fresh = resnet18(weights=None)
        fresh.fc = nn.Linear(fresh.fc.in_features, 3)
        apply_freeze(fresh, strategy)
        counts[strategy] = parameter_summary(fresh)["trainable"]
    assert counts["feature_extraction"] < counts["partial"] < counts["full"]

    probe = resnet18(weights=None)
    probe.fc = nn.Linear(probe.fc.in_features, 3)
    apply_freeze(probe, "partial")
    frozen_before = probe.layer1[0].bn1.running_mean.clone()
    live_before = probe.layer4[0].bn1.running_mean.clone()
    apply_train_mode(probe, "partial")
    output = probe(torch.randn(4, 3, 64, 64))
    output.sum().backward()
    assert torch.equal(probe.layer1[0].bn1.running_mean, frozen_before)
    assert not torch.equal(probe.layer4[0].bn1.running_mean, live_before)
    assert probe.layer3[0].conv1.weight.grad is None
    assert probe.layer4[0].conv1.weight.grad is not None

    extractor = resnet18(weights=None)
    extractor.fc = nn.Linear(extractor.fc.in_features, 3)
    apply_freeze(extractor, "feature_extraction")
    before = extractor.bn1.running_mean.clone()
    apply_train_mode(extractor, "feature_extraction")
    extractor(torch.randn(4, 3, 64, 64)).sum().backward()
    assert torch.equal(extractor.bn1.running_mean, before)
    assert extractor.fc.weight.grad is not None
    assert extractor.conv1.weight.grad is None


def test_metrics_use_the_full_vector_and_expose_missing_class():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    proba = np.eye(3)[y_pred]
    metrics = compute_metrics(y_true, y_pred, proba, ["a", "b", "c"])
    assert metrics["support"] == 5
    assert metrics["missing_classes"] == []
    assert metrics["macro_f1"] == pytest.approx(
        compute_metrics(y_true, y_pred, None, ["a", "b", "c"])["macro_f1"]
    )
    incomplete = compute_metrics(np.array([0, 1]), np.array([0, 0]), None, ["a", "b", "c"])
    assert incomplete["roc_auc_ovr"] is None
    assert "c" in incomplete["missing_classes"]
    assert incomplete["per_class"][2]["support"] == 0


def test_grouped_bootstrap_returns_interval():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2])
    groups = np.array(["g1", "g1", "g2", "g2", "g3", "g3"])
    interval = grouped_bootstrap_macro_f1(y_true, y_pred, groups, n_classes=3, n_boot=50, seed=1)
    assert interval["low"] <= interval["median"] <= interval["high"]


def test_early_stopping_patience():
    stopper = EarlyStopping(patience=2)
    assert stopper.step(0.1) is True
    assert stopper.step(0.2) is True
    assert stopper.step(0.2) is False
    assert stopper.should_stop is False
    assert stopper.step(0.1) is False
    assert stopper.should_stop is True


def test_group_split_keeps_groups_intact_and_covers_classes():
    rows = []
    index = 0
    for group in range(5):
        rows.append(_row(index, "rare_a", f"sA{group}", group))
        index += 1
        for extra in range(3):
            rows.append(_row(index, "majority", f"sA{group}", group * 10 + extra))
            index += 1
    for group in range(5):
        rows.append(_row(index, "rare_b", f"sB{group}", 100 + group))
        index += 1
        for extra in range(2):
            rows.append(_row(index, "majority", f"sB{group}", 200 + group * 10 + extra))
            index += 1
    for group in range(10):
        for extra in range(4):
            rows.append(_row(index, "majority", f"sM{group}", 300 + group * 10 + extra))
            index += 1
    frame = pd.DataFrame(rows)
    assignments, _pairs, summary = make_assignments(frame, n_splits=5, merge_hamming=-1, review_hamming=-1)
    assert summary["n_splits"] == 5
    for fold, group in assignments.groupby("fold"):
        del fold
        assert set(group["class_name"]) == {"rare_a", "rare_b", "majority"}
    assert assignments.groupby("group_id")["fold"].nunique().max() == 1
    assert not set(assignments.loc[assignments["fold"] == 0, "image_id"]) & set(
        assignments.loc[assignments["fold"] == 1, "image_id"]
    )


def test_exact_duplicates_share_a_group():
    from src.data import assign_groups

    rows = [
        _row(0, "majority", "sample_a", 1),
        _row(1, "majority", "sample_b", 2),
    ]
    rows[0]["pixel_sha256"] = "same"
    rows[1]["pixel_sha256"] = "same"
    grouped, _pairs = assign_groups(pd.DataFrame(rows), merge_hamming=-1, review_hamming=-1)
    assert grouped["group_id"].nunique() == 1


def test_zip_path_traversal_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        safe_png_target("../evil.png", tmp_path)
    target = safe_png_target("data/amoeba/sample.png", tmp_path)
    assert target == tmp_path / "amoeba" / "sample.png"
    archive_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("../evil.png", b"nope")
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError):
            safe_png_target(archive.namelist()[0], tmp_path)


def test_training_resume_continues_from_the_saved_epoch(tmp_path: Path):
    from src.training import fit_model

    root = tmp_path / "images"
    records = []
    rng = np.random.default_rng(0)
    for index, label in enumerate([0, 1, 0, 1]):
        class_dir = root / f"c{label}"
        class_dir.mkdir(parents=True, exist_ok=True)
        image = rng.integers(0, 255, size=(24, 28, 3), dtype=np.uint8)
        Image.fromarray(image).save(class_dir / f"im{index}.png")
        records.append(
            {
                "relative_path": f"c{label}/im{index}.png",
                "label": label,
                "image_id": f"im{index}",
            }
        )
    frame = pd.DataFrame(records)
    train_frame, val_frame = frame.iloc[:2].reset_index(drop=True), frame.iloc[2:].reset_index(drop=True)

    def loaders(seed: int):
        def factory(epoch: int):
            from src.data import make_loader

            return make_loader(
                train_frame, root, 32, "P0", "A0", True, 2, seed + epoch, num_workers=0
            )

        from src.data import make_loader

        train_eval = make_loader(train_frame, root, 32, "P0", "A0", False, 2, seed, num_workers=0)
        val_loader = make_loader(val_frame, root, 32, "P0", "A0", False, 2, seed, num_workers=0)
        return factory, train_eval, val_loader

    def config(run_dir: Path, epochs: int, resume: bool) -> dict:
        return {
            "experiment_id": "resume",
            "architecture": "plankton_resnet",
            "finetune_strategy": "scratch",
            "preprocessing": "P0",
            "augmentation": "A0",
            "imbalance_strategy": "I0",
            "batch_size": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "max_epochs": epochs,
            "patience": 10,
            "seed": 7,
            "fold": 0,
            "eval_split": "cv_val",
            "image_size": 32,
            "grad_clip": 1.0,
            "scheduler_factor": 0.5,
            "scheduler_patience": 3,
            "min_lr": 1e-6,
            "focal_gamma": 2.0,
            "amp": False,
            "resume": resume,
            "prediction_path": str(run_dir / "pred.csv"),
        }

    continuous_dir = tmp_path / "continuous"
    factory, train_eval, val_loader = loaders(7)
    torch.manual_seed(0)
    model = PlanktonResNet(num_classes=2, dropout=0.0)
    continuous = fit_model(
        model,
        factory,
        train_eval,
        val_loader,
        nn.CrossEntropyLoss(),
        ["c0", "c1"],
        config(continuous_dir, 2, False),
        continuous_dir,
        torch.device("cpu"),
    )
    partial_dir = tmp_path / "partial"
    factory, train_eval, val_loader = loaders(7)
    torch.manual_seed(0)
    model = PlanktonResNet(num_classes=2, dropout=0.0)
    fit_model(
        model,
        factory,
        train_eval,
        val_loader,
        nn.CrossEntropyLoss(),
        ["c0", "c1"],
        config(partial_dir, 1, False),
        partial_dir,
        torch.device("cpu"),
    )
    assert (partial_dir / "last.pt").exists()
    assert (partial_dir / "best.pt").exists()
    checkpoint = torch.load(partial_dir / "last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scheduler", "scaler", "early_stopping", "rng", "best_state", "epoch", "history"):
        assert key in checkpoint
    assert checkpoint["epoch"] == 0
    assert isinstance(checkpoint["scaler"], dict)
    assert set(checkpoint["rng"]) >= {"python", "numpy", "torch"}
    assert checkpoint["early_stopping"]["best"] is not None
    assert "best" in checkpoint["scheduler"]
    best = torch.load(partial_dir / "best.pt", map_location="cpu", weights_only=False)
    assert "model" in best and best["epoch"] == 0
    factory, train_eval, val_loader = loaders(7)
    model = PlanktonResNet(num_classes=2, dropout=0.0)
    resumed = fit_model(
        model,
        factory,
        train_eval,
        val_loader,
        nn.CrossEntropyLoss(),
        ["c0", "c1"],
        config(partial_dir, 2, True),
        partial_dir,
        torch.device("cpu"),
    )
    continuous_history = pd.read_csv(continuous_dir / "history.csv")
    resumed_history = pd.read_csv(partial_dir / "history.csv")
    assert list(resumed_history["epoch"]) == [0, 1]
    assert resumed_history["val_macro_f1"].iloc[1] == pytest.approx(
        continuous_history["val_macro_f1"].iloc[1]
    )
    assert resumed["status"] == "completed"
    assert continuous["macro_f1"] == pytest.approx(resumed["macro_f1"])


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc(images.mean(dim=(2, 3)))


class _RepeatLoader:
    def __init__(self, steps: int) -> None:
        self.steps = steps
        self.images = torch.randn(2, 4, 8, 8)
        self.labels = torch.tensor([0, 1])

    def __iter__(self):
        for index in range(self.steps):
            yield self.images, self.labels, [f"a{index}", f"b{index}"]


def test_fp32_nonfinite_gradients_abort_without_completed_status(tmp_path: Path):
    from src.training import TrainingDiverged, fit_model

    model = _Tiny()
    model.fc.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    run_dir = tmp_path / "fp32"
    with pytest.raises(TrainingDiverged, match="outside AMP"):
        fit_model(
            model,
            lambda epoch: _RepeatLoader(2),
            _RepeatLoader(1),
            _RepeatLoader(1),
            nn.CrossEntropyLoss(),
            ["c0", "c1"],
            {
                "experiment_id": "diag",
                "architecture": "tiny",
                "finetune_strategy": "scratch",
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "max_epochs": 1,
                "patience": 2,
                "seed": 1,
                "grad_clip": 1.0,
                "scheduler_factor": 0.5,
                "scheduler_patience": 1,
                "min_lr": 1e-6,
                "amp": False,
                "resume": False,
                "prediction_path": str(run_dir / "pred.csv"),
            },
            run_dir,
            torch.device("cpu"),
        )
    assert not (run_dir / "metrics.json").exists()
    assert (run_dir / "stability_events.json").exists()


def test_single_amp_overflow_is_skipped_and_later_step_runs():
    from src.training import run_epoch_train

    model = _Tiny()
    seen = {"n": 0}

    def hook(grad):
        seen["n"] += 1
        if seen["n"] == 1:
            return torch.full_like(grad, float("inf"))
        return grad

    model.fc.weight.register_hook(hook)
    initial = model.fc.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    events = []
    _loss, steps, overflows = run_epoch_train(
        model,
        _RepeatLoader(3),
        nn.CrossEntropyLoss(),
        optimizer,
        scaler,
        torch.device("cpu"),
        "tiny",
        "scratch",
        1.0,
        True,
        epoch=0,
        events=events,
    )
    assert overflows == 1
    assert steps == 2
    assert len(events) == 1
    assert events[0]["batch_index"] == 0
    assert events[0]["use_amp"] is True
    assert events[0]["amp_scale"] is not None
    assert "fc.weight" in events[0]["nonfinite_parameters"]
    assert not torch.equal(model.fc.weight, initial)
    assert scaler.get_scale() < 65536.0


def test_amp_epoch_with_only_overflows_is_not_successful():
    from src.training import TrainingDiverged, run_epoch_train

    model = _Tiny()
    model.fc.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    with pytest.raises(TrainingDiverged, match="skipped"):
        run_epoch_train(
            model,
            _RepeatLoader(2),
            nn.CrossEntropyLoss(),
            optimizer,
            scaler,
            torch.device("cpu"),
            "tiny",
            "scratch",
            1.0,
            True,
        )


def test_amp_flag_blocks_reuse_of_the_other_precision():
    from src.experiments import IDENTITY_KEYS, find_reusable

    row = {key: "v" for key in IDENTITY_KEYS}
    row.update({"status": "completed", "experiment_id": "E02", "amp": True})
    other = dict(row)
    other["amp"] = False
    assert find_reusable(other, [row]) is None
    assert find_reusable(row, [row])["experiment_id"] == "E02"


def test_optimizer_state_follows_parameter_device():
    from src.training import _move_optimizer_state

    model = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    model(torch.ones(2, 4)).sum().backward()
    optimizer.step()
    saved = optimizer.state_dict()
    restored = torch.optim.AdamW(model.parameters(), lr=1e-3)
    restored.load_state_dict(saved)
    _move_optimizer_state(restored, torch.device("cpu"))
    parameter_device = next(model.parameters()).device
    seen = 0
    for state in restored.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                assert value.device == parameter_device
                seen += 1
    assert seen > 0


def test_stale_hash_is_not_reused_and_same_config_can_change_id():
    from src.experiments import IDENTITY_KEYS, find_reusable

    row = {key: "v" for key in IDENTITY_KEYS}
    row.update(
        {
            "status": "completed",
            "experiment_id": "E02",
            "batch_size": 16,
            "learning_rate": 0.0003,
            "code_sha256": "code",
            "data_sha256": "data",
            "split_sha256": "split",
            "protocol_sha256": "protocol",
        }
    )
    assert find_reusable(row, [row])["experiment_id"] == "E02"
    renamed = dict(row)
    renamed["experiment_id"] = "E06"
    assert find_reusable(renamed, [row])["experiment_id"] == "E02"
    for key in ("code_sha256", "data_sha256", "split_sha256", "protocol_sha256"):
        changed = dict(row)
        changed[key] = "other"
        assert find_reusable(changed, [row]) is None
    stale = dict(row)
    del stale["code_sha256"]
    assert find_reusable(row, [stale]) is None


def test_export_roundtrip_and_budget_bound(tmp_path: Path):
    from src.budget import program_upper_bound
    from src.exporting import export_results, import_results

    empty = program_upper_bound({})
    assert empty["upper_bound_seconds"] is None
    bound = program_upper_bound({"plankton_resnet": 2.0, "resnet18_full": 4.0})
    assert bound["upper_bound_seconds"] > 0
    assert "resnet18_feature" in bound["missing_profiles"]
    metrics = tmp_path / "artifacts" / "metrics" / "demo"
    metrics.mkdir(parents=True)
    (metrics / "metrics.json").write_text('{"status": "completed"}', encoding="utf-8")
    archive = export_results(tmp_path)
    assert archive is not None and archive.is_file()
    destination = tmp_path / "restored"
    copied = import_results(archive, destination)
    assert copied >= 1
    assert (destination / "artifacts" / "metrics" / "demo" / "metrics.json").exists()
    assert import_results(archive, destination) == 0


def test_gpu_benchmark_does_not_invent_numbers_without_cuda():
    from scripts.gpu_benchmark import main

    if torch.cuda.is_available():
        return
    assert main() == 2


def test_build_model_output_dim_follows_classes():
    model = build_model("plankton_resnet", 4, pretrained=False, strategy="scratch")
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 4)


def _row(index: int, class_name: str, sample_id: str, salt: int) -> dict:
    labels = {"rare_a": 0, "rare_b": 1, "majority": 2}
    return {
        "image_id": f"img{index}",
        "relative_path": f"{class_name}/img{index}.png",
        "class_name": class_name,
        "label": labels[class_name],
        "sample_id": sample_id,
        "is_readable": True,
        "pixel_sha256": f"pixel-{index}-{salt}",
        "dhash": f"{(salt * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF:016x}",
        "width": 80,
        "height": 40,
        "aspect_ratio": 2.0,
        "brightness_mean": 100.0,
        "contrast_std": 20.0,
    }
