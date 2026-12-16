"""Derived tables and figures from the saved A–F results.

Does not rewrite reports/experiment_results.csv and does not train.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import compute_metrics, grouped_bootstrap_macro_f1
from src.explainability import save_error_grid
from src.lineage import index_results, physical_source, run_label
from src.utils import display_name, get_root, setup_matplotlib

CLASS_NAMES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
BLOCKS = {
    "A_models": ["E01", "E01b", "E02", "E23", "E03", "E04", "E05"],
    "B_preprocessing": ["E06", "E07", "E08"],
    "C_augmentation": ["E10", "E11", "E12"],
    "D_imbalance": ["E13", "E14", "E15", "E16"],
    "E_batch": ["E17", "E18", "E19"],
    "F_recipe": ["E20S", "E20R", "E20T1", "E20T2", "E20T3"],
}
LABELS = {
    "E01": "Majority",
    "E01b": "Logistic regression",
    "E02": "PlanktonResNet",
    "E23": "ResNet18 scratch",
    "E03": "Feature extraction",
    "E04": "Partial fine-tuning",
    "E05": "Full fine-tuning",
    "E06": "P0",
    "E07": "P1 Gaussian",
    "E08": "P2 CLAHE",
    "E10": "A0",
    "E11": "A1",
    "E12": "A2",
    "E13": "I0",
    "E14": "I1",
    "E15": "I2",
    "E16": "I3",
    "E17": "batch 8",
    "E18": "batch 16",
    "E19": "batch 32",
    "E20S": "PlanktonResNet",
    "E20R": "ResNet18 scratch",
    "E20T1": "Feature extraction",
    "E20T2": "Partial",
    "E20T3": "Full",
}


def _rows(frame: pd.DataFrame) -> list[dict]:
    records = frame.to_dict(orient="records")
    for record in records:
        for key in ("fold", "seed"):
            if record.get(key) is not None and not (isinstance(record[key], float) and np.isnan(record[key])):
                record[key] = int(record[key])
        if isinstance(record.get("reused_from"), float) and np.isnan(record["reused_from"]):
            record["reused_from"] = None
        if pd.isna(record.get("amp")):
            record["amp"] = False
    return records


def configuration_table(cited: pd.DataFrame, indexed: dict) -> pd.DataFrame:
    rows = []
    for experiment_id, group in cited.groupby("experiment_id", sort=True):
        scores = group["macro_f1"].astype(float)
        physical = []
        for record in _rows(group):
            physical.append(run_label(physical_source(record, indexed)))
        rows.append(
            {
                "experiment_id": experiment_id,
                "label": LABELS.get(experiment_id, experiment_id),
                "architecture": group["architecture"].iloc[0],
                "finetune_strategy": group["finetune_strategy"].iloc[0],
                "preprocessing": group["preprocessing"].iloc[0],
                "augmentation": group["augmentation"].iloc[0],
                "imbalance_strategy": group["imbalance_strategy"].iloc[0],
                "batch_size": group["batch_size"].iloc[0],
                "macro_f1_mean": float(scores.mean()),
                "macro_f1_std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "macro_f1_min": float(scores.min()),
                "macro_f1_max": float(scores.max()),
                "n_folds": int(len(group)),
                "n_physical_runs": int(len(set(physical))),
                "physical_runs": ";".join(sorted(set(physical))),
                "n_reused_rows": int((group["status"] == "skipped_duplicate").sum()),
            }
        )
    return pd.DataFrame(rows)


def bar_block(table: pd.DataFrame, ids: list[str], title: str, path: Path) -> None:
    part = table.set_index("experiment_id").loc[ids]
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    positions = np.arange(len(ids))
    axis.bar(positions, part["macro_f1_mean"], color="#3C6E71", width=0.72)
    axis.errorbar(
        positions,
        part["macro_f1_mean"],
        yerr=part["macro_f1_std"],
        fmt="none",
        ecolor="#1D1D1D",
        capsize=3,
    )
    axis.set_xticks(positions, [LABELS.get(item, item) for item in ids], rotation=25, ha="right")
    axis.set_ylabel("Macro-F1, среднее по фолдам 0–3")
    axis.set_ylim(0, 1.05)
    axis.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def learning_curves(root: Path, path: Path) -> None:
    series = [
        ("E02_fold0_seed42_cv_val_amp", "PlanktonResNet, I1"),
        ("E03_fold0_seed42_cv_val_amp", "Feature extraction, I1"),
        ("E23_fold0_seed42_cv_val_amp", "ResNet18 scratch, I1"),
        ("E05_fold0_seed42_cv_val_amp", "Full fine-tuning, I1"),
        ("E13_fold0_seed42_cv_val_amp", "Full fine-tuning, I0"),
    ]
    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    for name, label in series:
        history = pd.read_csv(root / "artifacts" / "checkpoints" / name / "history.csv")
        axis.plot(history["epoch"] + 1, history["val_macro_f1"], label=label)
    axis.set_xlabel("Эпоха")
    axis.set_ylabel("Macro-F1 на validation фолда 0")
    axis.set_ylim(0, 1.05)
    axis.set_title("Кривые одного development-фолда, seed 42")
    axis.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    setup_matplotlib()
    root = get_root()
    derived = root / "reports" / "derived"
    figures = root / "artifacts" / "figures"
    derived.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(root / "reports" / "experiment_results.csv")
    records = _rows(results)
    indexed = index_results(records)
    cited = results[
        results["status"].isin(["completed", "skipped_duplicate"])
        & (results["eval_split"] == "cv_val")
        & (results["seed"] == 42)
    ].copy()
    table = configuration_table(cited, indexed)
    table.to_csv(derived / "configuration_means_seed42.csv", index=False)
    for name, ids in BLOCKS.items():
        bar_block(
            table,
            ids,
            "Seed 42, среднее и стандартное отклонение по фолдам 0–3",
            figures / f"block_{name}.png",
        )

    stability = results[(results["experiment_id"] == "E20T3") & (results["eval_split"] == "cv_val")]
    seed_rows = []
    for seed, group in stability.groupby("seed"):
        physical = [run_label(physical_source(record, indexed)) for record in _rows(group)]
        scores = group["macro_f1"].astype(float)
        seed_rows.append(
            {
                "seed": int(seed),
                "macro_f1_mean": float(scores.mean()),
                "macro_f1_std": float(scores.std(ddof=1)),
                "macro_f1_min": float(scores.min()),
                "macro_f1_max": float(scores.max()),
                "n_folds": int(len(group)),
                "n_physical_runs": int(len(set(physical))),
                "physical_runs": ";".join(sorted(set(physical))),
            }
        )
    seed_table = pd.DataFrame(seed_rows).sort_values("seed")
    seed_table.to_csv(derived / "e20t3_by_seed.csv", index=False)
    fig, axis = plt.subplots(figsize=(6.4, 4.2))
    for seed, group in stability.groupby("seed"):
        ordered = group.sort_values("fold")
        axis.plot(ordered["fold"], ordered["macro_f1"], marker="o", label=f"seed {int(seed)}")
    axis.set_xlabel("Development fold")
    axis.set_ylabel("Macro-F1")
    axis.set_xticks([0, 1, 2, 3])
    axis.set_ylim(0.5, 1.05)
    axis.set_title("E20T3: четыре фолда при трёх seed")
    axis.legend()
    fig.savefig(figures / "e20t3_seeds.png")
    plt.close(fig)

    assignments = pd.read_csv(root / "data" / "splits" / "assignments.csv")
    parts = []
    for fold in range(4):
        label = run_label(physical_source(
            next(record for record in records if record["experiment_id"] == "E20T3" and record["seed"] == 42 and record["fold"] == fold and record["eval_split"] == "cv_val"),
            indexed,
        ))
        frame = pd.read_csv(root / "artifacts" / "predictions" / f"{label}.csv")
        frame["fold"] = fold
        frame["physical_run"] = label
        parts.append(frame)
    oof = pd.concat(parts, ignore_index=True)
    oof = oof.merge(
        assignments[["image_id", "relative_path", "group_id", "class_name"]],
        on="image_id",
        how="left",
    )
    oof_path = root / "artifacts" / "predictions" / "selected_E20T3_seed42_oof.csv"
    oof.to_csv(oof_path, index=False)
    proba_cols = [column for column in oof.columns if column.startswith("proba_")]
    pooled = compute_metrics(
        oof["y_true"].to_numpy(),
        oof["y_pred"].to_numpy(),
        oof[proba_cols].to_numpy() if proba_cols else None,
        CLASS_NAMES,
    )
    uncertainty = grouped_bootstrap_macro_f1(
        oof["y_true"].to_numpy(),
        oof["y_pred"].to_numpy(),
        oof["group_id"].to_numpy(),
        n_classes=3,
    )
    fold_scores = [
        float(record["macro_f1"])
        for record in records
        if record["experiment_id"] == "E20T3" and record["seed"] == 42 and record["eval_split"] == "cv_val"
    ]
    payload = {
        "configuration": "E20T3",
        "seed": 42,
        "physical_runs": sorted(oof["physical_run"].unique().tolist()),
        "aggregation": "pooled out-of-fold predictions of the four development models; seed 42 reuses E13",
        "fold_macro_f1_mean": float(np.mean(fold_scores)),
        "fold_macro_f1_std": float(np.std(fold_scores, ddof=1)),
        "pooled_macro_f1": pooled["macro_f1"],
        "class_outcomes": pooled["class_outcomes"],
        "confusion_matrix": pooled["confusion_matrix"],
        "per_class": pooled["per_class"],
        "grouped_bootstrap_macro_f1": uncertainty,
        "significance_test": None,
        "n_errors": int((oof["y_true"] != oof["y_pred"]).sum()),
        "note": (
            "Интервал — групповой bootstrap по пробам, 1000 выборок, перцентили 2.5 и 97.5. "
            "Это описание разброса при повторной выборке групп, не тест превосходства моделей. "
            "Fold 4 в эту оценку не входит."
        ),
    }
    (root / "artifacts" / "metrics" / "uncertainty_oof.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (derived / "oof_selected_seed42.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    errors = oof[oof["y_true"] != oof["y_pred"]].copy()
    errors["true_name"] = errors["y_true"].map(lambda value: CLASS_NAMES[int(value)])
    errors["pred_name"] = errors["y_pred"].map(lambda value: CLASS_NAMES[int(value)])
    errors.to_csv(derived / "oof_errors_selected_seed42.csv", index=False)
    save_error_grid(oof, root / "data" / "raw", CLASS_NAMES, figures / "error_grid.png")

    matrix = np.asarray(pooled["confusion_matrix"], dtype=float)
    fig, axis = plt.subplots(figsize=(5.2, 4.4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(3), [display_name(name) for name in CLASS_NAMES], rotation=20, ha="right")
    axis.set_yticks(range(3), [display_name(name) for name in CLASS_NAMES])
    axis.set_xlabel("Предсказание")
    axis.set_ylabel("Истинный класс")
    axis.set_title("OOF, конфигурация E20T3, seed 42")
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(int(matrix[i, j])), ha="center", va="center")
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.savefig(figures / "oof_confusion_selected.png")
    plt.close(fig)

    outcomes = pd.DataFrame(pooled["class_outcomes"])
    fig, axis = plt.subplots(figsize=(6.2, 4.0))
    positions = np.arange(len(outcomes))
    axis.bar(positions, outcomes["correct"], color="#3C6E71", label="верно")
    axis.bar(positions, outcomes["incorrect"], bottom=outcomes["correct"], color="#D1495B", label="ошибка")
    axis.set_xticks(positions, [display_name(name) for name in outcomes["class_name"]])
    axis.set_ylabel("Изображения, фолды 0–3")
    axis.set_title("Абсолютные исходы OOF, E20T3 seed 42")
    axis.legend()
    fig.savefig(figures / "oof_class_counts.png")
    plt.close(fig)

    confirmation = results[results["eval_split"] == "confirmation"][
        ["experiment_id", "seed", "status", "macro_f1", "balanced_accuracy", "accuracy", "support", "epochs_ran", "best_epoch"]
    ]
    confirmation.to_csv(derived / "confirmation_fold4.csv", index=False)
    learning_curves(root, figures / "learning_curves_fold0.png")

    benchmark_rows = []
    for path, device in (
        (root / "artifacts" / "metrics" / "gpu_benchmark_tesla_t4.json", "Tesla T4"),
        (root / "artifacts" / "metrics" / "gpu_benchmark_rtx5060ti.json", "RTX 5060 Ti"),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for profile, values in payload["profiles"].items():
            benchmark_rows.append(
                {
                    "device": device,
                    "profile": profile,
                    "epoch_seconds_mean": values["epoch_seconds_mean"],
                    "max_memory_mb": values["max_memory_mb"],
                }
            )
    benchmark = pd.DataFrame(benchmark_rows)
    benchmark.to_csv(derived / "gpu_benchmark.csv", index=False)
    profiles = list(benchmark["profile"].unique())
    fig, axis = plt.subplots(figsize=(8.0, 4.4))
    width = 0.36
    positions = np.arange(len(profiles))
    for offset, device in enumerate(["Tesla T4", "RTX 5060 Ti"]):
        part = benchmark[benchmark["device"] == device].set_index("profile").loc[profiles]
        axis.bar(positions + (offset - 0.5) * width, part["epoch_seconds_mean"], width=width, label=device)
    axis.set_xticks(positions, profiles, rotation=20, ha="right")
    axis.set_ylabel("Секунды на эпоху, среднее двух эпох")
    axis.set_title("Benchmark, AMP, batch 16")
    axis.legend()
    fig.savefig(figures / "gpu_benchmark.png")
    plt.close(fig)
    print(f"derived rows {len(table)} oof {len(oof)} errors {len(errors)}")


if __name__ == "__main__":
    main()
