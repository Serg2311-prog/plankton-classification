"""Regression tests for experiment selection after the stage B tie."""

from src.experiments import choose_experiment, mean_macro_f1, minority_recall

MAJORITY = "Mesodinium_sp"


def _classes(rare_a: float, rare_b: float) -> list[dict]:
    return [
        {"class_name": "Leegaardiella_ovalis", "recall": rare_a},
        {"class_name": "amoeba", "recall": rare_b},
        {"class_name": MAJORITY, "recall": 1.0},
    ]


def _row(experiment: str, fold: int, macro_f1: float, recalls: tuple[float, float], **extra) -> dict:
    row = {
        "experiment_id": experiment,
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
        "seed": 42,
        "fold": fold,
        "eval_split": "cv_val",
        "image_size": 224,
        "protocol_sha256": "protocol",
        "split_sha256": "split",
        "code_sha256": "code",
        "data_sha256": "data",
        "focal_gamma": 2.0,
        "amp": True,
        "status": "completed",
        "macro_f1": macro_f1,
        "per_class": _classes(*recalls),
        "reused_from": None,
    }
    row.update(extra)
    return row


def _duplicate(source: dict, experiment: str) -> dict:
    copied = dict(source)
    copied["experiment_id"] = experiment
    copied["status"] = "skipped_duplicate"
    copied["reused_from"] = (
        f"{source['experiment_id']}_fold{source['fold']}_seed{source['seed']}_"
        f"{source['eval_split']}_{'amp' if source.get('amp') else 'fp32'}"
    )
    return copied


def test_equal_macro_f1_uses_minority_recall():
    rows = [
        _row("E06", 0, 0.9, (1.0, 1.0)),
        _row("E07", 0, 0.9, (0.0, 0.0)),
    ]
    assert choose_experiment(rows, ["E07", "E06"], MAJORITY, prefer="E06") == "E06"
    assert minority_recall(rows, "E06", MAJORITY) > minority_recall(rows, "E07", MAJORITY)


def test_full_tie_keeps_base_configuration_even_when_it_is_not_first():
    rows = [
        _row("E07", 0, 0.95, (1.0, 0.5)),
        _row("E08", 0, 0.95, (1.0, 0.5)),
        _row("E06", 0, 0.95, (1.0, 0.5)),
    ]
    assert choose_experiment(rows, ["E07", "E08", "E06"], MAJORITY, prefer="E06") == "E06"


def test_prefer_does_not_override_a_strictly_better_score():
    rows = [
        _row("E06", 0, 0.90, (1.0, 1.0)),
        _row("E07", 0, 0.95, (1.0, 1.0)),
    ]
    assert choose_experiment(rows, ["E06", "E07"], MAJORITY, prefer="E06") == "E07"


def test_skipped_duplicate_counts_when_source_configuration_and_metrics_match():
    source = _row("E05", 0, 0.95, (1.0, 0.5))
    duplicate = _duplicate(source, "E06")
    alternative = _row("E07", 0, 0.95, (1.0, 0.5))
    rows = [source, duplicate, alternative]
    assert mean_macro_f1(rows, "E06") == mean_macro_f1(rows, "E07")
    assert minority_recall(rows, "E06", MAJORITY) == minority_recall(rows, "E07", MAJORITY)
    assert choose_experiment(rows, ["E07", "E06"], MAJORITY, prefer="E06") == "E06"


def test_skipped_duplicate_without_source_or_metrics_is_ignored():
    valid = _row("E07", 0, 0.4, (0.5, 0.5))
    orphan = _duplicate(_row("E05", 0, 0.99, (1.0, 1.0)), "E06")
    orphan["reused_from"] = "E05_fold0_seed42_cv_val_amp"
    incomplete = _duplicate(_row("E05", 1, 0.99, (1.0, 1.0)), "E06")
    incomplete["per_class"] = []
    mismatched = _duplicate(_row("E05", 2, 0.99, (1.0, 1.0)), "E06")
    mismatched["preprocessing"] = "P1"
    source = _row("E05", 2, 0.99, (1.0, 1.0))
    rows = [valid, orphan, incomplete, mismatched, source]
    assert mean_macro_f1(rows, "E06") == -1.0
    assert choose_experiment(rows, ["E06", "E07"], MAJORITY, prefer="E06") == "E07"


def test_completed_row_with_missing_macro_f1_does_not_count():
    broken = _row("E06", 0, 0.99, (1.0, 1.0))
    broken["macro_f1"] = None
    valid = _row("E07", 0, 0.2, (0.0, 0.0))
    rows = [broken, valid]
    assert mean_macro_f1(rows, "E06") == -1.0
    assert choose_experiment(rows, ["E06", "E07"], MAJORITY, prefer="E06") == "E07"
