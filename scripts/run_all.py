"""Sequential experiment driver.

Development folds are used for every comparison. The confirmation fold is
evaluated once, after the recipe has been selected.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import extract_zip, locate_zip
from src.data import (
    build_manifest,
    data_fingerprint,
    discover_images,
    make_assignments,
    make_loader,
)
from src.eda import run_eda
from src.evaluation import compute_metrics, grouped_bootstrap_macro_f1
from src.lineage import index_results, physical_source, run_label
from src.budget import SessionBudget
from src.experiments import (
    choose_experiment,
    code_sha256,
    data_sha256,
    file_sha256,
    load_results,
    mean_macro_f1,
    minority_recall,
    protocol_sha256,
    run_name,
    run_neural,
    run_sklearn,
    skipped,
)
from src.exporting import export_results, import_results
from src.lifecycle import guard_disk, persist_records
from src.storage import StorageError, StorageManager
from src.explainability import save_error_grid, save_gradcam_grid, save_pca
from src.models import build_model
from src.utils import (
    choose_device,
    environment_report,
    get_data_root,
    get_out_root,
    limit_threads,
    load_protocol,
    read_json,
    setup_matplotlib,
    write_json,
)


def ensure_raw(data_root: Path) -> None:
    if discover_images(data_root):
        return
    count = extract_zip(locate_zip(), data_root)
    print(f"extracted {count} images", flush=True)


def ensure_manifest(data_root: Path, out_root: Path) -> pd.DataFrame:
    path = out_root / "data" / "manifest.csv"
    meta_path = out_root / "data" / "manifest_meta.json"
    fingerprint = data_fingerprint(data_root)
    if path.exists() and meta_path.exists():
        saved = read_json(meta_path)
        if saved.get("fingerprint") == fingerprint:
            return pd.read_csv(path)
    manifest = build_manifest(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    write_json(meta_path, {"fingerprint": fingerprint})
    return manifest


def ensure_splits(manifest: pd.DataFrame, out_root: Path) -> tuple[pd.DataFrame, dict]:
    protocol = load_protocol()
    split_dir = out_root / "data" / "splits"
    assignments_path = split_dir / "assignments.csv"
    meta_path = split_dir / "split_meta.json"
    merge_hamming = int(protocol["near_duplicate_merge_hamming"])
    review_hamming = int(protocol["near_duplicate_review_hamming"])
    readable_rows = int(manifest["is_readable"].sum())
    if assignments_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if (
            meta.get("manifest_rows") == readable_rows
            and meta.get("merge_hamming") == merge_hamming
            and meta.get("n_splits") == int(protocol["n_splits"])
        ):
            return pd.read_csv(assignments_path), meta
    assignments, near_pairs, summary = make_assignments(
        manifest,
        n_splits=int(protocol["n_splits"]),
        merge_hamming=merge_hamming,
        review_hamming=review_hamming,
    )
    split_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(assignments_path, index=False)
    near_pairs.to_csv(split_dir / "near_pairs.csv", index=False)
    summary.update(
        {
            "manifest_rows": readable_rows,
            "confirmation_fold": int(protocol["confirmation_fold"]),
            "dev_folds": [int(fold) for fold in protocol["dev_folds"]],
            "group_definition": (
                "IFCB sample id (instrument_year_day_time). Exact pixel duplicates "
                "and perceptual pairs with dHash Hamming distance <= "
                f"{merge_hamming} are merged into one group before the split."
            ),
            "why_not_image_level_split": (
                "Каждый файл содержит идентификатор пробы IFCB. ROI одной пробы "
                "разделяют условия съёмки, поэтому проба не должна попадать в разные выборки."
            ),
            "why_not_single_holdout_only": (
                "В миноритарных классах 10 и 14 изображений, и все они лежат в смешанных "
                "пробах. Отдельный test из 15% оставил бы 1–2 объекта класса. "
                "Сравнение конфигураций выполняется по 4 development folds; "
                "fold подтверждения не участвует в выборе."
            ),
        }
    )
    write_json(meta_path, summary)
    return assignments, summary


def neural_template(spec: dict, protocol: dict, split_sha: str, code_sha: str, data_sha: str, stage: str) -> dict:
    return {
        "experiment_id": spec["id"],
        "architecture": spec["architecture"],
        "pretrained": bool(spec["pretrained"]),
        "finetune_strategy": spec["finetune_strategy"],
        "preprocessing": protocol["base_preprocessing"],
        "augmentation": protocol["base_augmentation"],
        "imbalance_strategy": protocol["base_imbalance"],
        "batch_size": int(protocol["base_batch_size"]),
        "learning_rate": float(protocol["learning_rate"]),
        "weight_decay": float(protocol["weight_decay"]),
        "max_epochs": int(protocol["max_epochs"]),
        "patience": int(protocol["patience"]),
        "image_size": int(protocol["image_size"]),
        "grad_clip": float(protocol["grad_clip"]),
        "scheduler_factor": float(protocol["scheduler_factor"]),
        "scheduler_patience": int(protocol["scheduler_patience"]),
        "min_lr": float(protocol["min_lr"]),
        "focal_gamma": float(protocol["focal_gamma"]),
        "protocol_sha256": protocol_sha256(),
        "split_sha256": split_sha,
        "code_sha256": code_sha,
        "data_sha256": data_sha,
        "stage": stage,
        "amp": True,
        "resume": True,
        "seed": int(protocol["seed"]),
        "fold": int(protocol["dev_folds"][0]),
        "eval_split": "cv_val",
    }


def sklearn_template(kind: str, experiment_id: str, protocol: dict, split_sha: str, code_sha: str, data_sha: str, stage: str) -> dict:
    architecture = "dummy_most_frequent" if kind == "dummy" else "logreg_covariates"
    return {
        "experiment_id": experiment_id,
        "architecture": architecture,
        "pretrained": False,
        "finetune_strategy": "none",
        "preprocessing": "none",
        "augmentation": "A0",
        "imbalance_strategy": "I0" if kind == "dummy" else "class_weight_balanced",
        "batch_size": None,
        "learning_rate": None,
        "weight_decay": None,
        "max_epochs": 0,
        "patience": 0,
        "image_size": None,
        "focal_gamma": float(protocol["focal_gamma"]),
        "protocol_sha256": protocol_sha256(),
        "split_sha256": split_sha,
        "code_sha256": code_sha,
        "data_sha256": data_sha,
        "stage": stage,
        "amp": False,
        "seed": int(protocol["seed"]),
        "fold": int(protocol["dev_folds"][0]),
        "eval_split": "cv_val",
    }


def run_matrix(config, assignments, data_root, class_names, folds, seeds, eval_split, kind, budget=None):
    outputs = []
    for seed in seeds:
        for fold in folds:
            if int(fold) == int(load_protocol()["confirmation_fold"]) and eval_split != "confirmation":
                raise RuntimeError("development-прогон не может использовать фолд подтверждения")
            current = dict(config)
            current["seed"] = int(seed)
            current["fold"] = int(fold)
            current["eval_split"] = eval_split
            if kind == "neural" and budget is not None:
                allowed, reason = budget.permit(current)
                if not allowed:
                    print(reason, flush=True)
                    write_json(
                        get_out_root() / "artifacts" / "metrics" / "time_budget_stop.json",
                        {"reason": reason, "experiment_id": current.get("experiment_id"), "fold": int(fold), "seed": int(seed)},
                    )
                    export_results(get_out_root())
                    return outputs, True
            print(f"run {run_name(current)}", flush=True)
            _print_resources(current)
            try:
                guard_disk(get_out_root())
            except StorageError as exc:
                print(str(exc), flush=True)
                return outputs, True
            if kind == "sklearn":
                outputs.append(run_sklearn(current, assignments, class_names))
            else:
                outputs.append(run_neural(current, assignments, data_root, class_names))
            if outputs[-1].get("status") == "failed":
                print(f"failed: {outputs[-1].get('notes')}", flush=True)
            export_results(get_out_root())
            if not persist_records(get_out_root(), f"after {run_name(current)}"):
                return outputs, True
    return outputs, False


def _print_resources(config: dict) -> None:
    sizes = StorageManager(get_out_root()).measure()
    gpu = ""
    if torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info()
        gpu = f" gpu_free_mib={free / 1024 ** 2:.0f}"
    completed = sum(1 for row in load_results() if row.get("status") in {"completed", "skipped_duplicate"})
    print(
        " ".join(
            [
                f"stage={config.get('stage')}",
                f"experiment={config.get('experiment_id')}",
                f"fold={config.get('fold')}",
                f"completed={completed}",
                f"free_gib={sizes.get('free', 0) / 1024 ** 3:.2f}",
                f"tree_gib={sizes.get('tree', 0) / 1024 ** 3:.2f}",
            ]
        )
        + gpu,
        flush=True,
    )


def probe(data_root: Path, assignments: pd.DataFrame, protocol: dict) -> dict:
    device = choose_device()
    class_names = sorted(assignments["class_name"].unique())
    fold = int(protocol["dev_folds"][0])
    train = assignments[assignments["fold"] != fold]
    train = train[train["fold"] != int(protocol["confirmation_fold"])]
    loader = make_loader(
        train.head(8),
        data_root,
        int(protocol["image_size"]),
        "P0",
        "A0",
        train=False,
        batch_size=4,
        seed=0,
        num_workers=0,
    )
    batch = next(iter(loader))
    images, labels, _ids = batch
    images = images.to(device)
    labels = labels.to(device)
    model = build_model("plankton_resnet", len(class_names), pretrained=False, strategy="scratch").to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(protocol["learning_rate"]))
    losses = []
    started = time.perf_counter()
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("probe loss is not finite")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    elapsed = time.perf_counter() - started
    if not (losses[-1] < losses[0]):
        raise RuntimeError(f"one-batch overfit did not reduce loss: {losses}")
    report = {
        "device": str(device),
        "overfit_losses": losses,
        "seconds_for_6_steps": elapsed,
        "batch_shape": list(images.shape),
        "finite": True,
    }
    write_json(get_out_root() / "artifacts" / "metrics" / "probe.json", report)
    print(
        f"probe ok on {device}: loss {losses[0]:.4f} -> {losses[-1]:.4f} in {elapsed:.1f}s",
        flush=True,
    )
    return report


def final_analysis(selected_id: str, assignments: pd.DataFrame, data_root: Path, protocol: dict) -> None:
    out = get_out_root()
    class_names = sorted(assignments["class_name"].unique())
    label_of = {name: int(label) for name, label in assignments.groupby("class_name")["label"].first().items()}
    del label_of
    parts = []
    indexed = index_results(load_results())
    for fold in protocol["dev_folds"]:
        matches = [
            row
            for row in load_results()
            if row.get("experiment_id") == selected_id
            and row.get("fold") == int(fold)
            and row.get("seed") == int(protocol["seed"])
            and row.get("eval_split") == "cv_val"
            and row.get("status") in {"completed", "skipped_duplicate"}
        ]
        if not matches:
            continue
        physical = physical_source(matches[0], indexed)
        source = run_label(physical)
        prediction_path = out / "artifacts" / "predictions" / f"{run_name(matches[0])}.csv"
        if not prediction_path.exists():
            prediction_path = out / "artifacts" / "predictions" / f"{source}.csv"
        if not prediction_path.exists():
            continue
        frame = pd.read_csv(prediction_path)
        frame = frame.merge(
            assignments[["image_id", "relative_path", "group_id", "class_name"]],
            on="image_id",
            how="left",
        )
        parts.append(frame)
    if not parts:
        return
    oof = pd.concat(parts, ignore_index=True)
    oof_path = out / "artifacts" / "predictions" / f"{selected_id}_oof_seed{protocol['seed']}.csv"
    oof.to_csv(oof_path, index=False)
    save_error_grid(oof, data_root, class_names, out / "artifacts" / "figures" / "error_grid.png")
    uncertainty = grouped_bootstrap_macro_f1(
        oof["y_true"].to_numpy(),
        oof["y_pred"].to_numpy(),
        oof["group_id"].to_numpy(),
        n_classes=len(class_names),
    )
    pooled = compute_metrics(
        oof["y_true"].to_numpy(),
        oof["y_pred"].to_numpy(),
        None,
        class_names,
    )
    fold_scores = [
        float(row["macro_f1"])
        for row in load_results()
        if row.get("experiment_id") == selected_id
        and row.get("seed") == int(protocol["seed"])
        and row.get("eval_split") == "cv_val"
        and row.get("status") in {"completed", "skipped_duplicate"}
        and row.get("macro_f1") is not None
    ]
    write_json(
        out / "artifacts" / "metrics" / "uncertainty_oof.json",
        {
            "experiment_id": selected_id,
            "fold_macro_f1_mean": float(np.mean(fold_scores)) if fold_scores else None,
            "fold_macro_f1_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else None,
            "pooled_macro_f1": pooled["macro_f1"],
            "class_outcomes": pooled["class_outcomes"],
            "confusion_matrix": pooled["confusion_matrix"],
            "significance_test": None,
            "note": (
                "Среднее и стандартное отклонение считаются по фолдам. "
                "Pooled Macro F1 считается по объединённым OOF-предсказаниям. "
                "Малые различия не объявляются значимыми: отдельного теста нет, "
                "а в каждом фолде только два изображения Leegaardiella ovalis."
            ),
            **uncertainty,
        },
    )
    confirmation = [
        row
        for row in load_results()
        if row.get("experiment_id") == selected_id and row.get("eval_split") == "confirmation" and row.get("status") in {"completed", "skipped_duplicate"}
    ]
    if not confirmation:
        return
    source = run_label(physical_source(confirmation[0], indexed))
    checkpoint = out / "artifacts" / "checkpoints" / source / "best.pt"
    if not checkpoint.exists():
        return
    device = choose_device()
    model = build_model(
        confirmation[0]["architecture"],
        len(class_names),
        pretrained=False,
        strategy=confirmation[0]["finetune_strategy"]
        if confirmation[0]["architecture"] == "plankton_resnet"
        else confirmation[0]["finetune_strategy"],
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    model.to(device)
    eval_frame = assignments[assignments["fold"] == int(protocol["confirmation_fold"])]
    loader = make_loader(
        eval_frame,
        data_root,
        int(protocol["image_size"]),
        confirmation[0]["preprocessing"],
        "A0",
        train=False,
        batch_size=8,
        seed=0,
        num_workers=0,
    )
    save_gradcam_grid(
        model, loader, class_names, device, out / "artifacts" / "figures" / "gradcam.png", limit=min(6, len(eval_frame))
    )
    save_pca(model, loader, class_names, device, out / "artifacts" / "figures" / "pca_confirmation.png")


def _open_stage(decisions: dict) -> str | None:
    if "block_a" not in decisions:
        return "A"
    if "block_b" not in decisions:
        return "B"
    if "block_c" not in decisions:
        return "C"
    if "block_d" not in decisions:
        return "D"
    if "block_e" not in decisions:
        return "E"
    if "confirmation_experiment" not in decisions:
        return "F"
    return None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--skip-eda", action="store_true")
    parser.add_argument("--stage", choices=["benchmark", "A", "B", "C", "D", "E", "F", "continue"])
    parser.add_argument("--persist", action="store_true", help="Публиковать записи в приватный датасет после каждого прогона")
    parser.add_argument("--only", default="", help="Один experiment id внутри выбранного этапа")
    parser.add_argument("--soft-hours", type=float, default=5.0)
    parser.add_argument("--session-hours", type=float, default=9.0)
    parser.add_argument("--import-results", default="", help="Архив plankton_results.zip предыдущей сессии")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.persist:
        os.environ["PLANKTON_PERSIST"] = "1"
    limit_threads()
    setup_matplotlib()
    out_root = get_out_root()
    data_root = get_data_root()
    (out_root / "artifacts" / "logs").mkdir(parents=True, exist_ok=True)
    if args.import_results:
        copied = import_results(Path(args.import_results), out_root)
        print(f"imported {copied} files from {args.import_results}", flush=True)
    write_json(out_root / "artifacts" / "metrics" / "environment.json", environment_report())
    ensure_raw(data_root)
    manifest = ensure_manifest(data_root, out_root)
    assignments, split_meta = ensure_splits(manifest, out_root)
    print("split sizes", split_meta.get("fold_sizes"), "per class", split_meta.get("fold_class_counts"), flush=True)
    if not args.skip_eda:
        summary = run_eda(manifest, data_root, out_root / "artifacts" / "figures")
        print(
            "eda",
            summary["class_counts"],
            "imbalance",
            round(summary["imbalance_ratio"], 2),
            flush=True,
        )
    probe(data_root, assignments, load_protocol())
    if args.probe_only:
        return 0
    if args.stage == "benchmark":
        from scripts.gpu_benchmark import main as run_benchmark

        code = run_benchmark()
        export_results(out_root)
        return code
    if not args.smoke and args.stage is None:
        print(
            "Укажите один этап: --stage benchmark, A, B, C, D, E или F. "
            "Все обучения одним запуском не стартуют.",
            flush=True,
        )
        return 2
    device = choose_device()
    if device.type != "cuda" and not args.allow_cpu and not args.smoke:
        print(
            "Этап не запущен: CUDA недоступна. "
            "Локально доступны аудит, EDA, тесты и probe. "
            "Длительное обучение на CPU требует явного --allow-cpu.",
            flush=True,
        )
        return 2
    benchmark_path = out_root / "artifacts" / "metrics" / "gpu_benchmark.json"
    if device.type == "cuda" and not args.smoke and not benchmark_path.exists():
        print(
            "Сначала выполните --stage benchmark. "
            "Оценка времени по коэффициенту CPU/GPU не используется.",
            flush=True,
        )
        return 2
    protocol = load_protocol()
    grid = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    split_sha = file_sha256(out_root / "data" / "splits" / "assignments.csv")
    code_sha = code_sha256()
    data_sha = data_sha256(manifest)
    class_names = sorted(assignments["class_name"].unique())
    majority = assignments["class_name"].value_counts().idxmax()
    dev_folds = [int(fold) for fold in protocol["dev_folds"]]
    if int(protocol["confirmation_fold"]) in dev_folds:
        raise RuntimeError("фолд подтверждения попал в development")
    seeds = [int(protocol["seed"])]
    stage = "smoke" if args.smoke else args.stage
    if args.smoke:
        dev_folds = dev_folds[:1]
        protocol = dict(protocol)
        protocol["max_epochs"] = 1
        protocol["patience"] = 1
    soft_hours = min(float(args.soft_hours), float(args.session_hours) - 0.5)
    budget = SessionBudget(soft_hours * 3600)
    if benchmark_path.exists():
        budget.load_measurements(read_json(benchmark_path))
    decisions_path = out_root / "artifacts" / "metrics" / "decisions.json"
    decisions = read_json(decisions_path) if decisions_path.exists() else {}
    if stage == "continue":
        stage = _open_stage(decisions)
        if stage is None:
            print("Незавершённых этапов нет.", flush=True)
            return 0
        print("continue from", stage, flush=True)

    def save_decisions() -> None:
        write_json(decisions_path, decisions)
        export_results(out_root)
        if not persist_records(out_root, f"decisions {stage}"):
            raise SystemExit(2)

    def templates(spec_or_kind, experiment_id=None):
        if isinstance(spec_or_kind, str):
            return sklearn_template(spec_or_kind, experiment_id, protocol, split_sha, code_sha, data_sha, stage)
        return neural_template(spec_or_kind, protocol, split_sha, code_sha, data_sha, stage)

    def run_factor(spec, experiment_id, **changes):
        if args.only and experiment_id != args.only:
            return False
        config = templates(spec)
        config["experiment_id"] = experiment_id
        config["stage"] = stage
        config.update(changes)
        _outputs, stopped = run_matrix(
            config, assignments, data_root, class_names, dev_folds, seeds, "cv_val", "neural", budget
        )
        return stopped

    if stage in {"smoke", "A"}:
        for baseline in grid["baselines"]:
            if args.only and baseline["id"] != args.only:
                continue
            config = templates(baseline["kind"], baseline["id"])
            run_matrix(config, assignments, data_root, class_names, dev_folds, seeds, "cv_val", "sklearn", budget)
        specs = {item["id"]: item for item in grid["block_a"]}
        if args.smoke:
            specs = {key: value for key, value in specs.items() if key == "E02"}
        for spec in specs.values():
            if run_factor(spec, spec["id"]):
                save_decisions()
                return 0
        if args.smoke:
            decisions["smoke"] = "only E01, E01b and one epoch of E02"
            save_decisions()
            return 0
        if args.only:
            save_decisions()
            print("single configuration finished", args.only, flush=True)
            return 0
        rows = load_results()
        block_a_ids = [item["id"] for item in grid["block_a"]]
        best_a = choose_experiment(rows, block_a_ids, majority)
        if mean_macro_f1(rows, best_a) < 0:
            raise RuntimeError("Этап A не дал завершённого нейросетевого прогона")
        decisions["block_a"] = {
            "selected": best_a,
            "scores": {item: mean_macro_f1(rows, item) for item in block_a_ids},
        }
        save_decisions()
        if stage == "A":
            print("stage A finished", best_a, flush=True)
            if args.stage != "continue":
                return 0
            stage = "B"
    if "block_a" not in decisions:
        print("Сначала завершите этап A. Фолд подтверждения ещё не используется.", flush=True)
        return 2
    specs = {item["id"]: item for item in grid["block_a"]}
    selected_spec = specs[decisions["block_a"]["selected"]]
    recipe = {
        "preprocessing": protocol["base_preprocessing"],
        "augmentation": protocol["base_augmentation"],
        "imbalance_strategy": protocol["base_imbalance"],
        "batch_size": int(protocol["base_batch_size"]),
    }
    if stage == "B":
        rows = load_results()
        for value in grid["block_b"]["values"]:
            if run_factor(selected_spec, grid["block_b"]["ids"][value], preprocessing=value):
                save_decisions()
                return 0
        if args.only:
            save_decisions()
            print("single configuration finished", args.only, flush=True)
            return 0
        rows = load_results()
        b_ids = [grid["block_b"]["ids"][value] for value in grid["block_b"]["values"]]
        p0 = mean_macro_f1(rows, grid["block_b"]["ids"]["P0"])
        p1 = mean_macro_f1(rows, grid["block_b"]["ids"]["P1"])
        p2 = mean_macro_f1(rows, grid["block_b"]["ids"]["P2"])
        if p1 > p0 or p2 > p0:
            if run_factor(selected_spec, grid["block_b"]["ids"]["P3"], preprocessing="P3"):
                save_decisions()
                return 0
            b_ids.append(grid["block_b"]["ids"]["P3"])
            decisions["block_b_p3"] = "ran because P1 or P2 beat P0"
        else:
            skipped(
                templates(selected_spec) | {"experiment_id": "E09", "preprocessing": "P3", "stage": "B"},
                f"P3 пропущен: P1={p1:.4f}, P2={p2:.4f} не выше P0={p0:.4f}.",
            )
            decisions["block_b_p3"] = "skipped"
        rows = load_results()
        best_b = choose_experiment(rows, b_ids, majority, prefer=grid["block_b"]["ids"]["P0"])
        recipe["preprocessing"] = {grid["block_b"]["ids"][key]: key for key in grid["block_b"]["ids"]}[best_b]
        decisions["block_b"] = {
            "selected": best_b,
            "preprocessing": recipe["preprocessing"],
            "scores": {item: mean_macro_f1(rows, item) for item in b_ids},
        }
        save_decisions()
        print("stage B finished", recipe["preprocessing"], flush=True)
        if args.stage != "continue":
            return 0
        stage = "C"

    if "block_b" not in decisions:
        print("Сначала завершите этап B.", flush=True)
        return 2
    recipe["preprocessing"] = decisions["block_b"]["preprocessing"]
    if stage == "C":
        for value in grid["block_c"]["values"]:
            if run_factor(selected_spec, grid["block_c"]["ids"][value], preprocessing=recipe["preprocessing"], augmentation=value):
                save_decisions()
                return 0
        if args.only:
            save_decisions()
            print("single configuration finished", args.only, flush=True)
            return 0
        rows = load_results()
        c_ids = [grid["block_c"]["ids"][value] for value in grid["block_c"]["values"]]
        best_c = choose_experiment(
            rows, c_ids, majority, prefer=grid["block_c"]["ids"][protocol["base_augmentation"]]
        )
        recipe["augmentation"] = {grid["block_c"]["ids"][key]: key for key in grid["block_c"]["ids"]}[best_c]
        decisions["block_c"] = {
            "selected": best_c,
            "augmentation": recipe["augmentation"],
            "scores": {item: mean_macro_f1(rows, item) for item in c_ids},
        }
        save_decisions()
        print("stage C finished", recipe["augmentation"], flush=True)
        if args.stage != "continue":
            return 0
        stage = "D"

    if "block_c" not in decisions:
        print("Сначала завершите этап C.", flush=True)
        return 2
    recipe["augmentation"] = decisions["block_c"]["augmentation"]
    if stage == "D":
        for value in grid["block_d"]["values"]:
            if run_factor(
                selected_spec,
                grid["block_d"]["ids"][value],
                preprocessing=recipe["preprocessing"],
                augmentation=recipe["augmentation"],
                imbalance_strategy=value,
            ):
                save_decisions()
                return 0
        if args.only:
            save_decisions()
            print("single configuration finished", args.only, flush=True)
            return 0
        rows = load_results()
        d_ids = [grid["block_d"]["ids"][value] for value in grid["block_d"]["values"]]
        best_d = choose_experiment(
            rows, d_ids, majority, prefer=grid["block_d"]["ids"][protocol["base_imbalance"]]
        )
        recipe["imbalance_strategy"] = {grid["block_d"]["ids"][key]: key for key in grid["block_d"]["ids"]}[best_d]
        decisions["block_d"] = {
            "selected": best_d,
            "imbalance_strategy": recipe["imbalance_strategy"],
            "scores": {item: mean_macro_f1(rows, item) for item in d_ids},
        }
        save_decisions()
        print("stage D finished", recipe["imbalance_strategy"], flush=True)
        if args.stage != "continue":
            return 0
        stage = "E"

    if "block_d" not in decisions:
        print("Сначала завершите этап D.", flush=True)
        return 2
    recipe["imbalance_strategy"] = decisions["block_d"]["imbalance_strategy"]
    if stage == "E":
        for value in grid["block_e"]["values"]:
            if run_factor(
                selected_spec,
                grid["block_e"]["ids"][str(value)],
                preprocessing=recipe["preprocessing"],
                augmentation=recipe["augmentation"],
                imbalance_strategy=recipe["imbalance_strategy"],
                batch_size=int(value),
            ):
                save_decisions()
                return 0
        if args.only:
            save_decisions()
            print("single configuration finished", args.only, flush=True)
            return 0
        rows = load_results()
        e_ids = [grid["block_e"]["ids"][str(value)] for value in grid["block_e"]["values"]]
        best_e = choose_experiment(
            rows,
            e_ids,
            majority,
            prefer=grid["block_e"]["ids"][str(int(protocol["base_batch_size"]))],
        )
        recipe["batch_size"] = int({grid["block_e"]["ids"][str(key)]: int(key) for key in grid["block_e"]["values"]}[best_e])
        decisions["block_e"] = {
            "selected": best_e,
            "batch_size": recipe["batch_size"],
            "scores": {item: mean_macro_f1(rows, item) for item in e_ids},
        }
        save_decisions()
        print("stage E finished", recipe["batch_size"], flush=True)
        if args.stage != "continue":
            return 0
        stage = "F"

    if "block_e" not in decisions:
        print("Сначала завершите этап E. Фолд 4 по-прежнему не используется.", flush=True)
        return 2
    recipe["batch_size"] = int(decisions["block_e"]["batch_size"])
    for spec in grid["block_f"]:
        if run_factor(
            spec,
            spec["id"],
            preprocessing=recipe["preprocessing"],
            augmentation=recipe["augmentation"],
            imbalance_strategy=recipe["imbalance_strategy"],
            batch_size=int(recipe["batch_size"]),
        ):
            save_decisions()
            return 0
    if args.only:
        save_decisions()
        print("single configuration finished", args.only, flush=True)
        return 0
    rows = load_results()
    f_ids = [item["id"] for item in grid["block_f"]]
    prefer_f = next(
        item["id"]
        for item in grid["block_f"]
        if item["architecture"] == selected_spec["architecture"]
        and item["finetune_strategy"] == selected_spec["finetune_strategy"]
    )
    best_f = choose_experiment(rows, f_ids, majority, prefer=prefer_f)
    decisions["block_f"] = {"selected": best_f, "recipe": recipe, "scores": {item: mean_macro_f1(rows, item) for item in f_ids}}
    selected_final = next(item for item in grid["block_f"] if item["id"] == best_f)
    stability_seeds = [int(seed) for seed in protocol["stability_seeds"] if int(seed) != int(protocol["seed"])]
    final_config = templates(selected_final)
    final_config["experiment_id"] = best_f
    final_config.update(recipe)
    final_config["stage"] = "F"
    if not args.only:
        _outputs, stopped = run_matrix(
            final_config, assignments, data_root, class_names, dev_folds, stability_seeds, "cv_val", "neural", budget,
        )
        if stopped:
            save_decisions()
            return 0
        _outputs, stopped = run_matrix(
            final_config, assignments, data_root, class_names,
            [int(protocol["confirmation_fold"])], [int(protocol["seed"])], "confirmation", "neural", budget,
        )
        if stopped:
            save_decisions()
            print("этап F остановлен до оценки на фолде 4", flush=True)
            return 0
        for baseline in grid["baselines"]:
            config = templates(baseline["kind"], baseline["id"])
            run_matrix(
                config, assignments, data_root, class_names,
                [int(protocol["confirmation_fold"])], [int(protocol["seed"])], "confirmation", "sklearn", budget,
            )
    decisions["confirmation_experiment"] = best_f
    save_decisions()
    final_analysis(best_f, assignments, data_root, protocol)
    print("stage F finished", best_f, recipe, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
