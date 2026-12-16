"""Собрать итоговый ноутбук с исполняемым анализом сохранённых результатов."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind: str, text: str) -> dict:
    source = text.strip("\n") + "\n"
    payload = {
        "cell_type": kind,
        "id": hashlib.sha256(f"{kind}:{text}".encode("utf-8")).hexdigest()[:12],
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        payload["execution_count"] = None
        payload["outputs"] = []
    return payload


CELLS = [
    cell("markdown", """
# Классификация трёх классов планктона WHOI-Plankton

Учебное исследование изображений Imaging FlowCytobot. Основная метрика — Macro-F1. Этапы сравнения уже выполнены; ноутбук читает сохранённые журналы и предсказания. Полное обучение по умолчанию выключено: `RUN_EXPERIMENTS = False`.

Аналитический режим использует manifest, разбиение, таблицы и рисунки. Исследовательский режим дополнительно показывает исходные кадры, преобразования и карты Grad-CAM, если в каталоге есть PNG, веса и чекпоинты. Отсутствующие ресурсы не заменяются синтетическими измерениями. Синтетический контур, где он нужен для демонстрации оператора, подписан отдельно.
"""),
    cell("code", """
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

RUN_EXPERIMENTS = False
ROOT = Path.cwd().resolve()
if not (ROOT / "reports" / "experiment_results.csv").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
HAS_RAW = RAW.exists() and any(RAW.rglob("*.png"))
HAS_WEIGHTS = (ROOT / "weights" / "resnet18_imagenet.pth").is_file()
HAS_CUDA = bool(torch.cuda.is_available())
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 110, "savefig.bbox": "tight"})

environment = pd.DataFrame([{
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": HAS_CUDA,
    "raw_images": HAS_RAW,
    "imagenet_weights": HAS_WEIGHTS,
    "run_experiments": RUN_EXPERIMENTS,
}])
environment
"""),
    cell("markdown", """
## Данные

Источник — учебное подмножество WHOI-Plankton. В manifest 700 изображений трёх классов. Проверка ниже сверяет численности и, если каталог `data/raw` доступен, наличие файлов.
"""),
    cell("code", """
manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
assignments = pd.read_csv(ROOT / "data" / "splits" / "assignments.csv")
counts = manifest["class_name"].value_counts()
missing = []
if HAS_RAW:
    missing = [row.relative_path for row in manifest.itertuples() if not (RAW / row.relative_path).is_file()]
else:
    print("Исходные PNG в этом каталоге отсутствуют. Численности взяты из manifest и побайтно не перечитывались.")
integrity = pd.DataFrame([
    {"проверка": "изображения", "значение": len(manifest)},
    {"проверка": "Mesodinium_sp", "значение": int(counts["Mesodinium_sp"])},
    {"проверка": "amoeba", "значение": int(counts["amoeba"])},
    {"проверка": "Leegaardiella_ovalis", "значение": int(counts["Leegaardiella_ovalis"])},
    {"проверка": "уникальные pixel_sha256", "значение": int(manifest["pixel_sha256"].nunique())},
    {"проверка": "отсутствующие файлы", "значение": len(missing)},
])
assert list(integrity["значение"])[:4] == [700, 676, 14, 10]
assert integrity.loc[integrity["проверка"] == "отсутствующие файлы", "значение"].item() == 0
integrity
"""),
    cell("markdown", """
## Распределение классов

Отношение самого частого класса к самому редкому равно 67.6. Accuracy константного классификатора поэтому близка к 0.966 и не используется как критерий.
"""),
    cell("code", """
order = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
distribution = counts.reindex(order).rename("n").to_frame()
distribution["доля"] = distribution["n"] / distribution["n"].sum()
figure, axis = plt.subplots(figsize=(6.2, 3.4))
axis.bar(distribution.index, distribution["n"], color=["#4c78a8", "#f58518", "#54a24b"])
axis.set_ylabel("Изображения")
axis.set_title("Численности трёх классов")
plt.show()
distribution
"""),
    cell("markdown", """
## Размеры, яркость и контраст

Ширина, высота, средняя яркость и стандартное отклонение записаны в manifest при построении выборки.
"""),
    cell("code", """
size_summary = manifest.groupby("class_name")[["width", "height"]].agg(["min", "median", "max"])
figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
for axis, column in zip(axes, ["width", "height"]):
    for name in order:
        axis.hist(manifest.loc[manifest["class_name"] == name, column], bins=20, alpha=0.55, label=name)
    axis.set_title(column)
    axis.set_xlabel("пиксели")
axes[0].legend(fontsize=8)
plt.show()
size_summary
"""),
    cell("code", """
tone = manifest.groupby("class_name")[["brightness_mean", "contrast_std"]].agg(["median", "min", "max"])
figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
for axis, column in zip(axes, ["brightness_mean", "contrast_std"]):
    axis.boxplot(
        [manifest.loc[manifest["class_name"] == name, column] for name in order],
        tick_labels=order,
    )
    axis.set_title(column)
    axis.tick_params(axis="x", labelrotation=15)
plt.show()
tone
"""),
    cell("markdown", """
## Примеры классов

При наличии исходных файлов показан один кадр каждого класса. Иначе остаётся сохранённый обзор `artifacts/figures/examples_by_class.png`.

![Примеры трёх классов](../artifacts/figures/examples_by_class.png)
"""),
    cell("code", """
from PIL import Image

if HAS_RAW:
    figure, axes = plt.subplots(1, 3, figsize=(8.4, 3.2))
    for axis, name in zip(axes, order):
        row = manifest[manifest["class_name"] == name].iloc[0]
        with Image.open(RAW / row.relative_path) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(name, fontsize=9)
        axis.set_axis_off()
    plt.show()
else:
    print("Исходные PNG недоступны. Пример выше — сохранённый рисунок, не новый кадр.")
"""),
    cell("markdown", """
## Групповое разбиение

Группа — проба IFCB. Для каждого development-фолда обучающая часть состоит из остальных фолдов 0–3 и не содержит фолд 4. Фолд 4 служит подтверждающей валидацией: по нему выбирается эпоха одного отложенного запуска, но не конфигурация.
"""),
    cell("code", """
from src.data import split_frame

fold_rows = []
for fold in range(4):
    train = split_frame(assignments, fold, "train_dev")
    validation = split_frame(assignments, fold, "val_dev")
    confirmation = split_frame(assignments, fold, "confirmation")
    fold_rows.append({
        "fold": fold,
        "train": len(train),
        "validation": len(validation),
        "confirmation": len(confirmation),
        "train_validation": len(set(train.image_id) & set(validation.image_id)),
        "train_confirmation": len(set(train.image_id) & set(confirmation.image_id)),
        "validation_confirmation": len(set(validation.image_id) & set(confirmation.image_id)),
    })
fold_check = pd.DataFrame(fold_rows)
assert assignments.groupby("group_id")["fold"].nunique().max() == 1
assert (fold_check[["train_validation", "train_confirmation", "validation_confirmation"]] == 0).all().all()
fold_check
"""),
    cell("markdown", """
## Предобработка

Letterbox вписывает кадр в квадрат 224 без изменения пропорций. Затем серый канал повторяется и нормализуется средним и стандартным отклонением ImageNet. P1 — гауссово размытие с σ = 0.7. P2 — CLAHE с clip limit 2 и сеткой 8×8. P3 не входил в сравнение: P1 и P2 не улучшили P0.
"""),
    cell("code", """
import cv2
from src.preprocessing import apply_filter, letterbox, read_image, to_normalized_tensor, IMAGENET_MEAN, IMAGENET_STD

def demonstration_image():
    if HAS_RAW:
        row = manifest[manifest["class_name"] == "Leegaardiella_ovalis"].iloc[0]
        return read_image(str(RAW / row.relative_path)), f"кадр {row.image_id}"
    canvas = np.full((96, 180, 3), 228, dtype=np.uint8)
    cv2.ellipse(canvas, (90, 48), (30, 20), 0, 0, 360, (30, 30, 30), -1)
    cv2.line(canvas, (68, 34), (36, 12), (30, 30, 30), 1)
    return canvas, "синтетический контур для демонстрации оператора, не снимок планктона"

source, source_note = demonstration_image()
print(source_note)
boxed = letterbox(source, 224, fill=(128, 128, 128))
blurred = apply_filter(source, "P1")
equalized = apply_filter(source, "P2")
figure, axes = plt.subplots(1, 4, figsize=(9.2, 2.8))
for axis, image, title in zip(axes, [source, boxed, blurred, equalized], ["исходный", "letterbox", "P1 Gaussian", "P2 CLAHE"]):
    axis.imshow(image)
    axis.set_title(title, fontsize=9)
    axis.set_axis_off()
plt.show()
tensor = to_normalized_tensor(boxed)
normalization = pd.DataFrame({
    "канал": ["R", "G", "B"],
    "ImageNet_mean": IMAGENET_MEAN,
    "ImageNet_std": IMAGENET_STD,
    "среднее_тензора": tensor.mean(dim=(1, 2)).numpy(),
})
normalization
"""),
    cell("markdown", """
## Морфологические операции

Эрозия, дилатация, открытие и закрытие не входили в протокол качества. На снимках IFCB клетка темнее фона. Эрозия в градациях серого расширяет тёмные области, дилатация истончает тёмные выросты. Для `Leegaardiella ovalis` такие выросты являются различительным признаком. Рисунок показывает изменение формы и не измеряет Macro-F1.

![Морфология, визуальное сравнение](../artifacts/figures/morphology_preview.png)
"""),
    cell("code", """
gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY) if source.ndim == 3 else source
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
operations = {
    "исходный": gray,
    "эрозия": cv2.erode(gray, kernel),
    "дилатация": cv2.dilate(gray, kernel),
    "открытие": cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel),
    "закрытие": cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel),
}
figure, axes = plt.subplots(1, 5, figsize=(10.5, 2.6))
for axis, (title, image) in zip(axes, operations.items()):
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_title(title, fontsize=9)
    axis.set_axis_off()
figure.suptitle("Визуальное сравнение, не эксперимент качества")
plt.show()
"""),
    cell("markdown", """
## Аугментации

A1 включает отражение, поворот и слабое изменение яркости. A2 добавляет полный поворот и сдвиг с масштабом. При `train=False` загрузчик подставляет A0, поэтому валидация детерминирована.
"""),
    cell("code", """
from src.augmentations import apply_augmentation

rng = np.random.default_rng(7)
variants = [apply_augmentation(source, level, (128, 128, 128), rng) for level in ["A0", "A1", "A2"]]
figure, axes = plt.subplots(1, 3, figsize=(7.5, 2.8))
for axis, image, title in zip(axes, variants, ["A0", "A1", "A2"]):
    axis.imshow(image)
    axis.set_title(title)
    axis.set_axis_off()
plt.show()
"""),
    cell("markdown", """
## Архитектуры и заморозка

`PlanktonResNet` обучается с нуля. ResNet18 в экспериментах инициализировался весами ImageNet; ячейка ниже создаёт ту же архитектуру без загрузки весов, чтобы не обращаться к сети и не требовать файл весов. Подсчёт параметров от весов не зависит.
"""),
    cell("code", """
from src.models import PlanktonResNet, apply_freeze, build_model, parameter_summary

plankton = PlanktonResNet(num_classes=3, dropout=0.3)
plankton_summary = parameter_summary(plankton)
rows = [{"модель": "PlanktonResNet", "стратегия": "scratch", **plankton_summary}]
for strategy in ["feature_extraction", "partial", "full", "scratch"]:
    network = build_model("resnet18", 3, pretrained=False, strategy=strategy)
    apply_freeze(network, strategy)
    rows.append({"модель": "ResNet18", "стратегия": strategy, **parameter_summary(network)})
parameters = pd.DataFrame(rows)
assert int(parameters.loc[parameters["модель"] == "PlanktonResNet", "total"].iloc[0]) == 2795811
assert int(parameters.loc[(parameters["модель"] == "ResNet18") & (parameters["стратегия"] == "full"), "total"].iloc[0]) == 11178051
parameters
"""),
    cell("code", """
network = build_model("resnet18", 3, pretrained=False, strategy="feature_extraction")
apply_freeze(network, "feature_extraction")
trainable = pd.DataFrame([
    {"параметр": name, "элементы": int(value.numel())}
    for name, value in network.named_parameters() if value.requires_grad
])
trainable
"""),
    cell("markdown", """
## Функции потерь и дисбаланс

I0 — обычная кросс-энтропия. I1 — веса `N/(K·N_c)` только по обучающей части. I2 — веса примеров для сэмплера. I3 — focal loss с γ = 2. Веса и сэмплер одновременно не возвращаются.
"""),
    cell("code", """
from src.losses import build_criterion

labels = np.array([0, 1, 1, 1, 1, 1, 2, 2])
logits = torch.tensor([
    [2.0, 0.0, -1.0],
    [0.0, 2.0, 0.0],
    [0.0, 1.5, 0.2],
    [1.0, 0.2, 0.0],
    [0.2, 1.2, 0.1],
    [-0.4, 1.1, 0.3],
    [0.0, 0.2, 1.8],
    [0.4, 0.1, 1.4],
], dtype=torch.float32)
target = torch.tensor(labels)
loss_rows = []
for strategy in ["I0", "I1", "I2", "I3"]:
    criterion, sampler, weights = build_criterion(strategy, labels, 3, focal_gamma=2.0)
    loss_rows.append({
        "стратегия": strategy,
        "loss": float(criterion(logits, target)),
        "есть_веса_классов": weights is not None,
        "есть_веса_сэмплера": sampler is not None,
    })
losses = pd.DataFrame(loss_rows)
assert not ((losses["есть_веса_классов"]) & (losses["есть_веса_сэмплера"])).any()
losses
"""),
    cell("markdown", """
## Протокол и ранняя остановка

Общие условия нейронных запусков: AdamW, скорость обучения 3×10⁻⁴, weight decay 10⁻⁴, не более 30 эпох, параметр ранней остановки 7 эпох без строгого улучшения validation Macro-F1, снижение скорости вдвое, ограничение градиента 1.0. Development-фолды использовались и для выбора эпохи каждой модели, и для выбора конфигурации.
"""),
    cell("code", """
from src.training import EarlyStopping
from src.utils import load_protocol

protocol = load_protocol()
protocol_table = pd.DataFrame([
    {"параметр": key, "значение": str(protocol[key])}
    for key in ["max_epochs", "patience", "learning_rate", "weight_decay", "grad_clip", "confirmation_fold", "dev_folds", "seed"]
])
stopper = EarlyStopping(int(protocol["patience"]))
trace = []
for epoch, value in enumerate([0.20, 0.40, 0.40, 0.39, 0.38, 0.37, 0.36, 0.35, 0.34]):
    improved = stopper.step(value)
    trace.append({"epoch": epoch, "value": value, "improved": improved, "stop": stopper.should_stop})
assert trace[-1]["stop"] and not trace[-2]["stop"]
pd.DataFrame(trace)
"""),
    cell("code", """
protocol_table
"""),
    cell("markdown", """
## Запуск экспериментов

Полный цикл A–F в этом ноутбуке не повторяется. При `RUN_EXPERIMENTS = False` ячейка только фиксирует запрет. Повторение потребовало бы отдельного решения и не изменяет уже сохранённые результаты.
"""),
    cell("code", """
if RUN_EXPERIMENTS:
    raise RuntimeError("Полное обучение из ноутбука не выполняется. Используйте scripts/run_all.py отдельным решением.")
print("RUN_EXPERIMENTS = False. Новые эпохи не считаются.")
"""),
    cell("markdown", """
## Результаты этапов A–F

Строка со статусом `skipped_duplicate` ссылается на уже выполненный запуск и не считается новым обучением. Seed 42 отделён от seed 123 и 2026. Отрицательные результаты `PlanktonResNet` и замороженной головы сохранены: их Macro-F1 совпадает с классификатором большинства.
"""),
    cell("code", """
from src.lineage import index_results, physical_source, run_label

results = pd.read_csv(ROOT / "reports" / "experiment_results.csv")
status_counts = results["status"].value_counts()
assert len(results) == 112
assert int(status_counts["completed"]) == 91
assert int(status_counts["skipped_duplicate"]) == 20
assert int(status_counts["skipped"]) == 1
prediction_files = sorted((ROOT / "artifacts" / "predictions").glob("*.csv"))
original_predictions = [path for path in prediction_files if not path.name.startswith("selected_")]
assert len(original_predictions) == 111
assert len(prediction_files) == 112

records = results.to_dict(orient="records")
indexed = index_results(records)
resolved = []
for record in records:
    if record.get("eval_split") != "cv_val" or pd.isna(record.get("fold")):
        continue
    source = physical_source(record, indexed)
    resolved.append({
        "experiment_id": record["experiment_id"],
        "fold": int(record["fold"]),
        "seed": int(record["seed"]),
        "status": record["status"],
        "macro_f1": float(record["macro_f1"]),
        "source": run_label(source),
    })
resolved_frame = pd.DataFrame(resolved)
cited = resolved_frame[(resolved_frame["seed"] == 42)]
summary = (
    cited.groupby("experiment_id")["macro_f1"]
    .agg(mean="mean", std="std", folds="count")
    .reindex(["E01", "E01b", "E02", "E03", "E23", "E04", "E05", "E13", "E16", "E19", "E20R", "E20S", "E20T1", "E20T2", "E20T3"])
)
summary
"""),
    cell("code", """
labels = {
    "E01": "Большинство",
    "E01b": "Логистическая регрессия",
    "E02": "PlanktonResNet",
    "E03": "ResNet18, только голова",
    "E23": "ResNet18 с нуля, I1",
    "E20R": "ResNet18 с нуля, I0",
    "E04": "Частичное дообучение",
    "E05": "Полное дообучение, I1",
    "E13": "Полное дообучение, I0",
}
comparison = summary.loc[list(labels)].copy()
comparison.insert(0, "модель", comparison.index.map(labels))
figure, axis = plt.subplots(figsize=(8.0, 4.2))
axis.barh(comparison["модель"], comparison["mean"], xerr=comparison["std"], color="#4c78a8")
axis.set_xlabel("Средний Macro-F1 по фолдам 0–3, seed 42")
axis.set_xlim(0, 1.05)
plt.show()
comparison
"""),
    cell("markdown", """
Рисунок построен по средним фолдов 0–3. `E20R` ниже `E23`: это повторное обучение с нуля уже при обычной кросс-энтропии, а не замена результата этапа A. `E20S` и `E20T1` повторяют отрицательный результат собственной сети и замороженной головы.
"""),
    cell("markdown", """
## Независимый пересчёт по файлам предсказаний

Macro-F1 считается заново по столбцам `y_true` и `y_pred`. Для seed 42 конфигурация E20T3 повторно использует запуски E13: файлы предсказаний совпадают.
"""),
    cell("code", """
from sklearn.metrics import f1_score

def macro_from_file(experiment_id, fold, seed, precision):
    path = ROOT / "artifacts" / "predictions" / f"{experiment_id}_fold{fold}_seed{seed}_cv_val_{precision}.csv"
    frame = pd.read_csv(path)
    score = f1_score(frame["y_true"], frame["y_pred"], average="macro", labels=[0, 1, 2], zero_division=0)
    return float(score), path

checks = []
for experiment_id, precision in [("E01", "fp32"), ("E01b", "fp32"), ("E05", "amp"), ("E13", "amp"), ("E23", "amp")]:
    scores = [macro_from_file(experiment_id, fold, 42, precision)[0] for fold in range(4)]
    recorded = float(summary.loc[experiment_id, "mean"])
    checks.append({
        "experiment_id": experiment_id,
        "пересчёт": float(np.mean(scores)),
        "журнал": recorded,
        "расхождение": abs(float(np.mean(scores)) - recorded),
    })
same_bytes = []
for fold in range(4):
    left = (ROOT / "artifacts" / "predictions" / f"E13_fold{fold}_seed42_cv_val_amp.csv").read_bytes()
    right = (ROOT / "artifacts" / "predictions" / f"E20T3_fold{fold}_seed42_cv_val_amp.csv").read_bytes()
    same_bytes.append(left == right)
assert all(same_bytes)
recomputed = pd.DataFrame(checks)
assert (recomputed["расхождение"] < 1e-12).all()
recomputed
"""),
    cell("markdown", """
## Матрица ошибок и редкие классы

Объединённые вневыборочные предсказания четырёх запусков E13 содержат 560 изображений фолдов 0–3. Эта оценка не является полностью независимой: эпохи и сама конфигурация выбирались по тем же development-фолдам.
"""),
    cell("code", """
from sklearn.metrics import confusion_matrix

oof = pd.read_csv(ROOT / "artifacts" / "predictions" / "selected_E20T3_seed42_oof.csv")
names = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
matrix = confusion_matrix(oof["y_true"], oof["y_pred"], labels=[0, 1, 2])
figure, axis = plt.subplots(figsize=(4.6, 4.0))
image = axis.imshow(matrix, cmap="Blues")
axis.set_xticks([0, 1, 2], names, rotation=20, ha="right")
axis.set_yticks([0, 1, 2], names)
axis.set_xlabel("Предсказание")
axis.set_ylabel("Истинный класс")
for row in range(3):
    for column in range(3):
        axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
axis.set_title("Фолды 0–3, запуски E13")
plt.show()
per_class = pd.DataFrame({
    "класс": names,
    "верно": np.diag(matrix),
    "всего": matrix.sum(axis=1),
})
per_class["ошибки"] = per_class["всего"] - per_class["верно"]
assert int((oof["y_true"] == oof["y_pred"]).sum()) == 559
assert len(oof) == 560
per_class
"""),
    cell("markdown", """
## Диагностика сходимости

На полной выборке `PlanktonResNet` и замороженная голова останавливаются на 8-й эпохе с Macro-F1 классификатора большинства. Короткая проверка на 18 изображениях, по шесть каждого класса, взята только из обучающей части фолда 0. Замороженная голова достигает train Macro-F1 1.0: прогон FP32 занимает 24 эпохи, прогон AMP — 26 эпох. `PlanktonResNet` за 40 эпох подмножество не запоминает. Причина неудачи на полной выборке этими проверками не установлена. Влияние смешанной точности на полные запуски также не доказано: совпадение поведения на коротком подмножестве этого вывода не даёт. Диагностические метрики в таблицу сравнения не входят.
"""),
    cell("code", """
import json

diagnostic_rows = []
for path in sorted((ROOT / "artifacts" / "diagnostics").glob("*/summary.json")):
    payload = json.loads(path.read_text(encoding="utf-8"))
    diagnostic_rows.append({
        "id": payload["diagnostic_id"],
        "best_train_macro_f1": payload["best_train_macro_f1"],
        "epochs": payload["epochs_ran"],
        "seconds": round(payload["seconds"], 1),
        "in_comparison": payload["included_in_model_comparison"],
    })
diagnostics = pd.DataFrame(diagnostic_rows).set_index("id")
assert int(diagnostics.loc["DIAG_FE_FP32", "epochs"]) == 24
assert int(diagnostics.loc["DIAG_FE_AMP", "epochs"]) == 26
assert not bool(diagnostics["in_comparison"].any())
diagnostics
"""),
    cell("markdown", """
## Три начальных значения и групповой bootstrap

Три seed обучаются на одной и той же выборке. Среднее трёх seed поэтому не является оценкой по трём независимым выборкам. Двенадцать чисел фолдов также зависимы: у seed 42 четыре строки повторно используют E13. Групповой bootstrap описывает разброс при повторном выборе проб и не доказывает превосходство одной конфигурации над другой.
"""),
    cell("code", """
from src.evaluation import grouped_bootstrap_macro_f1

stability = resolved_frame[resolved_frame["experiment_id"] == "E20T3"]
seed_table = stability.groupby("seed")["macro_f1"].agg(mean="mean", std="std", minimum="min", maximum="max", folds="count")
seed_table.loc["среднее трёх seed", "mean"] = float(seed_table["mean"].mean())
figure, axis = plt.subplots(figsize=(5.2, 3.2))
axis.bar([str(int(seed)) for seed in seed_table.index[:3]], seed_table["mean"].iloc[:3], color="#4c78a8")
axis.set_ylim(0, 1.05)
axis.set_xlabel("seed")
axis.set_ylabel("Средний Macro-F1")
plt.show()
bootstrap = grouped_bootstrap_macro_f1(
    oof["y_true"].to_numpy(),
    oof["y_pred"].to_numpy(),
    oof["group_id"].to_numpy(),
    n_classes=3,
    n_boot=1000,
    seed=42,
)
print("bootstrap", {key: round(float(value), 6) for key, value in bootstrap.items()})
seed_table
"""),
    cell("markdown", """
## Ошибки

Единственная ошибка объединённых предсказаний — одно изображение `Leegaardiella ovalis`, отнесённое к `Mesodinium`. Различие полного дообучения с весами классов и без них на seed 42 также сводится к одной метке. Recall редкого класса описывает единицы изображений, а не долю в большой популяции.
"""),
    cell("code", """
errors = oof[oof["y_true"] != oof["y_pred"]][["image_id", "class_name", "y_true", "y_pred", "fold", "group_id"]]
assert len(errors) == 1
errors
"""),
    cell("markdown", """
## Grad-CAM и PCA

Карты строятся в пространстве кадра 224×224 по чекпоинту E13 фолда 2, если доступны исходные изображения и файл весов запуска. Эпоха этого чекпоинта выбрана на валидации того же фолда, поэтому карта не является объяснением на отложенном тесте. Она показывает область, повлиявшую на предсказанный логит.

![Grad-CAM фолда 2](../artifacts/figures/gradcam_e13_fold2.png)

![PCA признаков фолда 2](../artifacts/figures/pca_e13_fold2.png)

![Grad-CAM подтверждающего запуска; эпоха выбрана на фолде 4](../artifacts/figures/gradcam_confirmation.png)
"""),
    cell("code", """
checkpoint = ROOT / "artifacts" / "checkpoints" / "E13_fold2_seed42_cv_val_amp" / "best.pt"
if HAS_RAW and checkpoint.is_file():
    from torch.utils.data import DataLoader
    from src.data import PlanktonDataset
    from src.explainability import denormalize, grad_cam
    from src.models import build_model
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model("resnet18", 3, pretrained=False, strategy="full")
    model.load_state_dict(payload["model"])
    device = torch.device("cuda" if HAS_CUDA else "cpu")
    model.to(device).eval()
    sample = oof[oof["fold"] == 2].head(1).copy()
    sample["label"] = sample["y_true"]
    dataset = PlanktonDataset(sample, RAW, 224, "P0", "A0", train=False)
    images, labels, image_ids = next(iter(DataLoader(dataset, batch_size=1)))
    camera, predicted = grad_cam(model, images.to(device))
    figure, axes = plt.subplots(1, 2, figsize=(6.2, 3.2))
    axes[0].imshow(denormalize(images[0]))
    axes[1].imshow(denormalize(images[0]))
    axes[1].imshow(camera, cmap="viridis", alpha=0.45)
    for axis in axes:
        axis.set_axis_off()
    axes[0].set_title(f"истинный класс {int(labels[0])}")
    axes[1].set_title(f"предсказание {int(predicted)}")
    plt.show()
    print("изображение", image_ids[0], "чекпоинт фолда 2")
else:
    print("Для пересчёта Grad-CAM нужны исходные PNG и чекпоинт E13. Сохранённые рисунки приведены выше.")
"""),
    cell("code", """
if HAS_RAW and checkpoint.is_file():
    from sklearn.decomposition import PCA
    from src.models import extract_features
    frame = oof[oof["fold"] == 2].copy()
    frame["label"] = frame["y_true"]
    dataset = PlanktonDataset(frame, RAW, 224, "P0", "A0", train=False)
    features, labels = [], []
    with torch.no_grad():
        for images, batch_labels, _ids in DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0):
            features.append(extract_features(model, images.to(device)).cpu().numpy())
            labels.append(batch_labels.numpy())
    embedded = PCA(n_components=2, random_state=42).fit_transform(np.vstack(features))
    label_array = np.concatenate(labels)
    figure, axis = plt.subplots(figsize=(5.4, 4.2))
    for class_index, name in enumerate(names):
        mask = label_array == class_index
        axis.scatter(embedded[mask, 0], embedded[mask, 1], s=18, label=name)
    axis.legend(fontsize=8)
    axis.set_title("PCA признаков фолда 2, чекпоинт выбран на этом фолде")
    plt.show()
else:
    print("PCA не пересчитывалась: нет исходных изображений или чекпоинта.")
"""),
    cell("markdown", """
## Сравнение времени эпохи

Измерение состоит из двух эпох на каждом профиле и не является фактическим временем этапов A–F. Верхняя граница расписания предполагает 89 обучений по 30 эпох без ранней остановки.
"""),
    cell("code", """
benchmark = pd.read_csv(ROOT / "reports" / "derived" / "gpu_benchmark.csv")
profiles = list(benchmark["profile"].unique())
figure, axis = plt.subplots(figsize=(7.6, 3.6))
positions = np.arange(len(profiles))
for offset, device in enumerate(benchmark["device"].unique()):
    part = benchmark[benchmark["device"] == device].set_index("profile").loc[profiles]
    axis.bar(positions + offset * 0.36, part["epoch_seconds_mean"], width=0.36, label=device)
axis.set_xticks(positions + 0.18, profiles, rotation=20, ha="right")
axis.set_ylabel("Секунды на эпоху")
axis.legend()
plt.show()
benchmark
"""),
    cell("markdown", """
## Ограничения

Development-фолды участвовали в выборе эпох и конфигураций. Объединённые вневыборочные предсказания выбранной конфигурации поэтому не дают полностью независимой оценки обобщающей способности. Фолд 4 не является независимым тестом: эпоха подтверждающего запуска выбрана по его Macro-F1. Три seed используют одну выборку. Повторно использованные результаты не являются независимыми обучениями. Улучшение обычной кросс-энтропии относительно весов классов на seed 42 связано с изменением одной метки. Групповой bootstrap не доказывает статистическое превосходство. Отсутствие влияния смешанной точности на полные запуски не доказано. Причина, по которой `PlanktonResNet` не отделилась от большинства, не установлена. Морфологическое сравнение визуальное.

Редких изображений 10 и 14. Результат сравнивает конфигурации внутри этой выборки и не оценивает частоту ошибок на новых пробах.
"""),
    cell("markdown", """
## Выводы

На фолдах 0–3 полное дообучение ResNet18 с весами ImageNet, без фильтра, с аугментацией A1, обычной кросс-энтропией и batch 16 даёт средний Macro-F1 0.971915 при seed 42. Это запуски E13; запись E20T3 для того же seed их повторно использует. Seed 123 и 2026 дают 0.916052 и 0.927470. Среднее трёх seed равно 0.938479 и не заменяет оценку seed 42. Классификатор большинства, `PlanktonResNet` и замороженная голова остаются на 0.327582. В объединённых предсказаниях верны 559 ответов из 560.
"""),
    cell("markdown", """
## Источники

Olson R. J., Sosik H. M. A submersible imaging-in-flow instrument to analyze nano- and microplankton // Limnology and Oceanography: Methods. 2007.

Sosik H. M., Olson R. J. Automated taxonomic classification of phytoplankton sampled with imaging-in-flow cytometry // Limnology and Oceanography: Methods. 2007.

He K., Zhang X., Ren S., Sun J. Deep Residual Learning for Image Recognition // Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016.

WHOI-Plankton. https://hdl.handle.net/10.1575/1912/7341

## Примечание о подготовке текста

Пояснения подготовлены с использованием языковой модели в среде Cursor. Числа получены из сохранённых файлов и пересчитаны ячейками ноутбука. Авторство исследования языковой модели не приписывается.
"""),
]


def main() -> None:
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": CELLS,
    }
    destination = ROOT / "notebooks" / "plankton_classification_final.ipynb"
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(destination, "cells", len(CELLS))


if __name__ == "__main__":
    main()
