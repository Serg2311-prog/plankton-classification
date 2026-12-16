"""Rebuild the private Kaggle dataset archive. Does not upload it."""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DESTINATION = ROOT / "kaggle" / "staging" / "project_bundle.zip"
CHECKSUM = ROOT / "kaggle" / "staging" / "project_bundle.sha256"

INCLUDE_FILES = [
    "pytest.ini",
    "requirements.txt",
]
INCLUDE_TREES = ["src", "scripts", "configs", "tests"]
DATA_FILES = [
    "data/manifest.csv",
    "data/manifest_meta.json",
    "data/splits/assignments.csv",
    "data/splits/split_meta.json",
    "data/splits/near_pairs.csv",
]
WEIGHTS = "weights/resnet18_imagenet.pth"
EXPECTED_WEIGHT_BYTES = 46_830_571


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build() -> Path:
    raw = ROOT / "data" / "raw"
    images = sorted(path for path in raw.rglob("*.png") if path.is_file())
    if len(images) != 700:
        raise RuntimeError(f"expected 700 PNG, found {len(images)}")
    weights = ROOT / WEIGHTS
    if weights.stat().st_size != EXPECTED_WEIGHT_BYTES:
        raise RuntimeError(f"unexpected weights size {weights.stat().st_size}")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    temporary = DESTINATION.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in INCLUDE_FILES + DATA_FILES:
            path = ROOT / relative
            archive.write(path, relative.replace("\\", "/"))
        archive.write(weights, WEIGHTS)
        for tree in INCLUDE_TREES:
            for path in sorted((ROOT / tree).rglob("*")):
                if not path.is_file():
                    continue
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                arcname = path.relative_to(ROOT).as_posix()
                archive.write(path, arcname)
        for path in images:
            arcname = "images/" + path.relative_to(raw).as_posix()
            archive.write(path, arcname)
    temporary.replace(DESTINATION)
    digest = _sha256(DESTINATION)
    CHECKSUM.write_text(f"{digest}  project_bundle.zip\n", encoding="utf-8")
    return DESTINATION


def verify(path: Path = DESTINATION) -> dict:
    names = []
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"corrupt member {bad}")
        for info in archive.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path {name}")
            names.append(name)
        training = archive.read("src/training.py").decode("utf-8")
        experiments = archive.read("src/experiments.py").decode("utf-8")
        if "_move_optimizer_state" not in training:
            raise RuntimeError("Adam device fix is missing from the archive")
        if "code_sha256" not in experiments or "data_sha256" not in experiments:
            raise RuntimeError("identity hashes are missing from the archive")
        persistence = archive.read("src/persistence.py").decode("utf-8")
        if "download_root" not in persistence or "current > before" not in persistence:
            raise RuntimeError("persistence version check is missing from the archive")
        resume = archive.read("src/resume_manager.py").decode("utf-8")
        if "_copy_unpacked" not in resume:
            raise RuntimeError("unpacked restore is missing from the archive")
        for required in (
            "src/budget.py",
            "src/exporting.py",
            "scripts/gpu_benchmark.py",
            "scripts/run_all.py",
            WEIGHTS,
            "configs/baseline.yaml",
            "data/splits/assignments.csv",
        ):
            if required not in names:
                raise RuntimeError(f"missing {required}")
        weight_size = archive.getinfo(WEIGHTS).file_size
        if weight_size != EXPECTED_WEIGHT_BYTES:
            raise RuntimeError(f"weights size in archive is {weight_size}")
    png = [name for name in names if name.startswith("images/") and name.endswith(".png")]
    by_class = {}
    for name in png:
        by_class[name.split("/")[1]] = by_class.get(name.split("/")[1], 0) + 1
    if by_class != {"Leegaardiella_ovalis": 10, "Mesodinium_sp": 676, "amoeba": 14}:
        raise RuntimeError(f"unexpected class counts {by_class}")
    recorded = CHECKSUM.read_text(encoding="utf-8").split()[0]
    actual = _sha256(path)
    if recorded != actual:
        raise RuntimeError("checksum file does not match the archive")
    return {
        "entries": len(names),
        "png": len(png),
        "classes": by_class,
        "weights_bytes": weight_size,
        "sha256": actual,
        "bytes": path.stat().st_size,
    }


if __name__ == "__main__":
    build()
    print(verify())
