"""Shared helpers: paths, seeds, JSON, plotting defaults."""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def get_root() -> Path:
    override = os.environ.get("PLANKTON_ROOT")
    return Path(override) if override else ROOT


def get_data_root() -> Path:
    override = os.environ.get("PLANKTON_DATA")
    return Path(override) if override else get_root() / "data" / "raw"


def get_out_root() -> Path:
    override = os.environ.get("PLANKTON_OUT")
    return Path(override) if override else get_root()


def project_path(*parts: str) -> Path:
    return get_out_root().joinpath(*parts)


def load_protocol() -> dict[str, Any]:
    path = get_root() / "configs" / "baseline.yaml"
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Protocol file is not a mapping: {path}")
    return data


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_epoch(seed: int, epoch: int) -> None:
    """Reseed every epoch so a resumed run repeats that epoch exactly."""
    set_seed(int(seed) + int(epoch) * 1009)


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def limit_threads() -> None:
    # Four physical cores; leave headroom so the UI and data loader stay responsive.
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def default_num_workers() -> int:
    # ROI files are about 10 KB. Extra worker processes spend more time
    # starting than they save, and Windows requires 0. The same setting is
    # used on Kaggle so the loader behavior does not depend on the host.
    return 0


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_json(path: Path, payload: Any) -> None:
    """Write JSON via a temporary file in the same directory, then replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(to_jsonable(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def setup_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "font.family": "DejaVu Sans",
            "axes.unicode_minus": False,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "savefig.bbox": "tight",
        }
    )


def display_name(class_name: str) -> str:
    if class_name.endswith("_sp"):
        return class_name[:-3].replace("_", " ") + " sp."
    return class_name.replace("_", " ")


def capture_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def environment_report() -> dict[str, Any]:
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    return {
        "python": sys.version,
        "platform": sys.platform,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "num_threads": torch.get_num_threads(),
    }
