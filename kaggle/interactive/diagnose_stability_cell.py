# Диагностика FP32 и AMP для текущей сессии Kaggle.
# После этой ячейки не запускайте ячейку копирования проекта: она затрёт патч.
# Если скопируете проект снова, выполните эту ячейку ещё раз.
# Новая версия датасета не загружается. Скриптовое ядро в очередь не отправляется.

RUN_BENCHMARK = True

import importlib
import sys
from pathlib import Path

import torch

PATCH = """
def _tensor_bounds(tensor: torch.Tensor) -> tuple[float | None, float | None, bool]:
    value = tensor.detach().float()
    finite = bool(torch.isfinite(value).all().item())
    if value.numel() == 0 or not finite:
        return None, None, finite
    return float(value.min().item()), float(value.max().item()), True


def nonfinite_parameter_names(model: nn.Module) -> list[str]:
    # Names of trainable parameters whose unscaled gradients are NaN or Inf.
    names = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all().item()):
            names.append(name)
    return names


def _stability_event(
    epoch: int,
    batch_index: int,
    images: torch.Tensor,
    labels: torch.Tensor,
    logits: torch.Tensor,
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    names: list[str],
) -> dict[str, Any]:
    input_min, input_max, input_finite = _tensor_bounds(images)
    logits_min, logits_max, logits_finite = _tensor_bounds(logits)
    loss_value = loss.detach().float()
    counts = torch.bincount(labels.detach().cpu().long()).tolist()
    return {
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "class_counts": counts,
        "input_min": input_min,
        "input_max": input_max,
        "input_finite": input_finite,
        "logits_min": logits_min,
        "logits_max": logits_max,
        "logits_finite": logits_finite,
        "loss": float(loss_value.item()) if bool(torch.isfinite(loss_value).all().item()) else None,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "amp_scale": float(scaler.get_scale()) if use_amp else None,
        "use_amp": bool(use_amp),
        "nonfinite_parameters": names,
    }


def run_epoch_train(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    architecture: str,
    strategy: str,
    grad_clip: float,
    use_amp: bool,
    epoch: int = 0,
    events: list[dict[str, Any]] | None = None,
) -> tuple[float, int, int]:
    # AMP overflow is skipped. FP32 non-finite gradients abort.

    set_learning_mode(model, architecture, strategy)
    total_loss = 0.0
    seen = 0
    steps = 0
    overflows = 0
    parameters = trainable_parameters(model)
    for batch_index, batch in enumerate(loader):
        images, labels, _image_ids = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        loss_value = loss.detach().float()
        if loss_value.ndim != 0 or not bool(torch.isfinite(loss_value).all().item()):
            raise TrainingDiverged(f"non-finite loss: {loss_value}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        bad_names = nonfinite_parameter_names(model)
        if bad_names:
            event = _stability_event(
                epoch, batch_index, images, labels, logits, loss, optimizer, scaler, use_amp, bad_names
            )
            if events is not None:
                events.append(event)
            print("STABILITY", event, flush=True)
            if not use_amp:
                raise TrainingDiverged(
                    "non-finite gradients outside AMP: " + ", ".join(bad_names[:12])
                )
            # scaler.step sees the overflow recorded by unscale_ and does not
            # call optimizer.step. scaler.update lowers the scale afterwards.
            scaler.step(optimizer)
            scaler.update()
            overflows += 1
            continue
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        scaler.step(optimizer)
        scaler.update()
        batch_size = int(labels.shape[0])
        total_loss += float(loss_value.item()) * batch_size
        seen += batch_size
        steps += 1
    if steps == 0 and overflows == 0:
        raise RuntimeError("Training loader produced no samples")
    if steps == 0:
        run_epoch_train.last_overflows = overflows
        raise TrainingDiverged(
            f"epoch {epoch}: all {overflows} optimizer steps were skipped after non-finite gradients"
        )
    run_epoch_train.last_overflows = overflows
    return total_loss / seen, steps, overflows


"""

PROJECT = Path("/kaggle/working/project")
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

training_path = PROJECT / "src" / "training.py"
source = training_path.read_text(encoding="utf-8")
marker = "def _tensor_bounds(" if "def _tensor_bounds(" in source else "def run_epoch_train("
start = source.index(marker)
end = source.index("@torch.no_grad()\ndef predict_loader(")
source = source[:start] + PATCH + source[end:]
old_call = """        train_loss, steps = run_epoch_train(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            config["architecture"],
            config["finetune_strategy"],
            float(config["grad_clip"]),
            use_amp,
        )
"""
new_call = """        train_loss, steps, _overflows = run_epoch_train(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            config["architecture"],
            config["finetune_strategy"],
            float(config["grad_clip"]),
            use_amp,
            epoch=epoch,
        )
"""
if old_call not in source and "train_loss, steps, _overflows = run_epoch_train(" not in source:
    raise RuntimeError("В training.py не найден вызов run_epoch_train. Патч не применён.")
source = source.replace(old_call, new_call, 1)
training_path.write_text(source, encoding="utf-8")

import src.training as training
import src.experiments as experiments
import scripts.gpu_benchmark as gpu_benchmark
import scripts.run_all as run_all

importlib.reload(training)
importlib.reload(experiments)
importlib.reload(run_all)
importlib.reload(gpu_benchmark)

print("use_amp в benchmark и neural template: True")
print("На CUDA use_amp = config['amp'] and cuda. Probe шёл без autocast, в FP32.")
print("Порядок: autocast, scale(loss).backward(), unscale_(), проверка, clip только для конечных градиентов, step(), update().")
print("При AMP неконечный градиент после unscale больше не обрывает эпоху: GradScaler пропускает шаг и снижает scale.")

from src.data import make_loader, split_frame
from src.losses import build_criterion
from src.models import build_model
from src.training import TrainingDiverged, fit_model
from src.utils import get_data_root, get_out_root, load_protocol, write_json

device = torch.device("cuda")
protocol = load_protocol()
data_root = get_data_root()
out_root = get_out_root()
assignments = __import__("pandas").read_csv(out_root / "data" / "splits" / "assignments.csv")
class_names = sorted(assignments["class_name"].unique())
fold = int(protocol["dev_folds"][0])
train_frame = split_frame(assignments, fold, "train_dev")
val_frame = split_frame(assignments, fold, "val_dev")
criterion, _, _ = build_criterion("I0", train_frame["label"].to_numpy(), len(class_names))


def factory(epoch):
    return make_loader(
        train_frame, data_root, int(protocol["image_size"]), "P0", "A1", True,
        int(protocol["base_batch_size"]), seed=1000 + epoch, num_workers=0,
    )


train_eval = make_loader(
    train_frame, data_root, int(protocol["image_size"]), "P0", "A1", False,
    int(protocol["base_batch_size"]), seed=1000, num_workers=0,
)
val_loader = make_loader(
    val_frame, data_root, int(protocol["image_size"]), "P0", "A1", False,
    int(protocol["base_batch_size"]), seed=1000, num_workers=0,
)
torch.manual_seed(1000)
seed_model = build_model("plankton_resnet", len(class_names), pretrained=False, strategy="scratch")
initial = {key: value.detach().cpu().clone() for key, value in seed_model.state_dict().items()}


def one_epoch(name, use_amp):
    run_dir = out_root / "artifacts" / "checkpoints" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    for path in run_dir.glob("*"):
        if path.is_file():
            path.unlink()
    model = build_model("plankton_resnet", len(class_names), pretrained=False, strategy="scratch")
    model.load_state_dict(initial)
    config = {
        "experiment_id": name,
        "architecture": "plankton_resnet",
        "finetune_strategy": "scratch",
        "learning_rate": float(protocol["learning_rate"]),
        "weight_decay": float(protocol["weight_decay"]),
        "max_epochs": 1,
        "patience": 2,
        "seed": 1000,
        "grad_clip": float(protocol["grad_clip"]),
        "scheduler_factor": float(protocol["scheduler_factor"]),
        "scheduler_patience": int(protocol["scheduler_patience"]),
        "min_lr": float(protocol["min_lr"]),
        "amp": use_amp,
        "resume": False,
        "prediction_path": str(run_dir / "pred.csv"),
    }
    try:
        result = fit_model(
            model, factory, train_eval, val_loader, criterion, class_names, config, run_dir, device,
        )
    except TrainingDiverged as exc:
        payload = {"status": "diverged", "experiment_id": name, "amp": use_amp, "notes": str(exc)}
        write_json(run_dir / "metrics.json", payload)
        print(name, "DIVERGED", exc, flush=True)
        return payload
    result["amp_overflow_steps"] = int(getattr(training.run_epoch_train, "last_overflows", 0))
    print(name, "completed", "overflows", result["amp_overflow_steps"], "macro_f1", result.get("macro_f1"), flush=True)
    return result


fp32 = one_epoch("diagnostic_fp32", False)
amp = one_epoch("diagnostic_amp", True)
print("FP32", {key: fp32.get(key) for key in ("status", "macro_f1", "amp_overflow_steps", "notes")})
print("AMP", {key: amp.get(key) for key in ("status", "macro_f1", "amp_overflow_steps", "notes")})

if fp32.get("status") != "completed":
    raise SystemExit("FP32 тоже разошёлся. Benchmark не запускаю. Пришлите строки STABILITY.")

if amp.get("status") != "completed":
    benchmark_path = PROJECT / "scripts" / "gpu_benchmark.py"
    benchmark_source = benchmark_path.read_text(encoding="utf-8")
    benchmark_path.write_text(benchmark_source.replace('"amp": True', '"amp": False'), encoding="utf-8")
    importlib.reload(gpu_benchmark)
    print("AMP не завершил эпоху. Benchmark этой сессии пойдёт в FP32.", flush=True)
else:
    print("AMP завершил ту же эпоху. Benchmark остаётся с AMP и пропуском overflow-шагов.", flush=True)

real_fit = gpu_benchmark.fit_model


def guarded_fit(*args, **kwargs):
    try:
        return real_fit(*args, **kwargs)
    except TrainingDiverged as exc:
        run_dir = args[7]
        config = args[6]
        write_json(run_dir / "metrics.json", {
            "experiment_id": config.get("experiment_id"),
            "status": "diverged",
            "amp": bool(config.get("amp")),
            "precision": "amp" if config.get("amp") else "fp32",
            "notes": str(exc),
        })
        raise


gpu_benchmark.fit_model = guarded_fit
if RUN_BENCHMARK:
    code = gpu_benchmark.main()
    print("benchmark exit", code, flush=True)
else:
    print("RUN_BENCHMARK = False, полный benchmark не запущен.", flush=True)
