"""Session time budget based on measured GPU epoch times.

Estimates are upper bounds at max_epochs. They are not a forecast of early
stopping, and they are not a CPU-to-GPU speed guess.
"""

from __future__ import annotations

import time
from typing import Any


# Upper count of neural trainings if P3 runs and no augmentation setting is
# reused. Identical configurations are still skipped at runtime.
STAGE_NEURAL_UPPER = {
    "A": 20,
    "B": 12,
    "C": 12,
    "D": 12,
    "E": 8,
    "F": 25,
}

PROFILE_OF = {
    ("plankton_resnet", "scratch"): "plankton_resnet",
    ("resnet18", "scratch"): "resnet18_scratch",
    ("resnet18", "feature_extraction"): "resnet18_feature",
    ("resnet18", "partial"): "resnet18_partial",
    ("resnet18", "full"): "resnet18_full",
}


class SessionBudget:
    def __init__(self, soft_seconds: float, started: float | None = None) -> None:
        self.soft_seconds = float(soft_seconds)
        self.started = time.perf_counter() if started is None else float(started)
        self.epoch_seconds: dict[str, float] = {}

    def remaining(self) -> float:
        return self.soft_seconds - (time.perf_counter() - self.started)

    def load_measurements(self, payload: dict[str, Any]) -> None:
        profiles = payload.get("profiles") or {}
        for name, row in profiles.items():
            value = row.get("epoch_seconds_mean")
            if value is not None and float(value) > 0:
                self.epoch_seconds[str(name)] = float(value)

    def permit(self, config: dict[str, Any]) -> tuple[bool, str]:
        if not self.epoch_seconds:
            return True, ""
        profile = PROFILE_OF.get((config.get("architecture"), config.get("finetune_strategy")))
        epoch_seconds = self.epoch_seconds.get(profile) if profile else None
        if epoch_seconds is None:
            epoch_seconds = max(self.epoch_seconds.values())
        need = float(epoch_seconds) * int(config["max_epochs"]) * 1.15
        # Two minutes left to write metrics and the export archive.
        if self.remaining() < need + 120:
            return False, (
                f"этап остановлен до {config.get('experiment_id')}: "
                f"осталось {self.remaining():.0f} с, оценка прогона {need:.0f} с "
                "по измеренному времени эпохи на GPU"
            )
        return True, ""


def program_upper_bound(epoch_seconds: dict[str, float], max_epochs: int = 30) -> dict[str, Any]:
    """Upper bound from measured epoch times. Missing profiles are listed, not guessed."""
    if not epoch_seconds:
        return {
            "upper_bound_seconds": None,
            "missing_profiles": sorted(set(PROFILE_OF.values())),
            "note": "Измерений GPU нет. Коэффициент ускорения CPU/GPU не используется.",
        }
    missing = [name for name in sorted(set(PROFILE_OF.values())) if name not in epoch_seconds]
    slowest = max(epoch_seconds.values())
    runs = sum(STAGE_NEURAL_UPPER.values())
    return {
        "upper_bound_seconds": float(slowest * max_epochs * runs),
        "slowest_epoch_seconds": float(slowest),
        "neural_runs_upper": runs,
        "max_epochs": max_epochs,
        "missing_profiles": missing,
        "stage_runs_upper": dict(STAGE_NEURAL_UPPER),
        "note": (
            "Верхняя граница: самая долгая измеренная эпоха, умноженная на максимум эпох "
            "и на верхнее число обучений. Ранняя остановка и повторное использование "
            "совпавших конфигураций это время уменьшают. Это не оценка момента остановки."
        ),
    }
