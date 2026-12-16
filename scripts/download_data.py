"""Extract the course ZIP into data/raw without modifying the archive."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import get_data_root, get_root

NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


def safe_png_target(name: str, dest_root: Path) -> Path | None:
    normalized = name.replace("\\", "/")
    if normalized.endswith("/"):
        return None
    parts = tuple(part for part in normalized.split("/") if part not in {"", "."})
    if any(part == ".." for part in parts):
        raise ValueError(f"path traversal blocked: {name}")
    if "__MACOSX" in parts or parts[-1] == ".DS_Store":
        return None
    if not parts[-1].lower().endswith(".png"):
        return None
    if len(parts) < 2:
        raise ValueError(f"PNG is not inside a class folder: {name}")
    class_name, filename = parts[-2], parts[-1]
    if not NAME_RE.fullmatch(class_name) or not NAME_RE.fullmatch(filename):
        raise ValueError(f"unexpected path component: {name}")
    return dest_root / class_name / filename


def extract_zip(zip_path: Path, dest_root: Path) -> int:
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC check failed on {bad}")
        count = 0
        for info in archive.infolist():
            target = safe_png_target(info.filename, dest_root)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as destination:
                destination.write(source.read())
            count += 1
    if count == 0:
        raise RuntimeError(f"No PNG images extracted from {zip_path}")
    return count


def locate_zip(explicit: str | None = None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = [
        get_root() / "data" / "data.zip",
        get_root().parent / "data.zip",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Архив data.zip не найден. Положите его в каталог проекта или на уровень выше, "
        "в папку итогового задания."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", dest="zip_path", default=None)
    parser.add_argument("--dest", default=None)
    args = parser.parse_args()
    destination = Path(args.dest) if args.dest else get_data_root()
    count = extract_zip(locate_zip(args.zip_path), destination)
    print(f"extracted {count} png files to {destination}")


if __name__ == "__main__":
    main()
