"""Kaggle entry point.

The dataset archive is unpacked by Kaggle under /kaggle/input. Code is copied
into the writable working directory; images and weights stay on the input mount.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def find_project() -> Path:
    for path in Path("/kaggle/input").rglob("baseline.yaml"):
        if path.parent.name == "configs":
            return path.parent.parent
    listing = [str(path) for path in Path("/kaggle/input").rglob("*")][:30]
    raise FileNotFoundError("Project configs were not found. Paths: " + " | ".join(listing))


def main() -> int:
    source = find_project()
    project = Path("/kaggle/working/project")
    if project.exists():
        shutil.rmtree(project)
    project.mkdir(parents=True)
    for name in ("src", "scripts", "configs"):
        shutil.copytree(source / name, project / name)
    data_out = Path("/kaggle/working/data")
    if (source / "data").exists():
        shutil.copytree(source / "data", data_out, dirs_exist_ok=True)
    os.environ["PLANKTON_ROOT"] = str(project)
    os.environ["PLANKTON_DATA"] = str(source / "images")
    os.environ["PLANKTON_OUT"] = "/kaggle/working"
    os.environ["PLANKTON_WEIGHTS"] = str(source / "weights" / "resnet18_imagenet.pth")
    sys.path.insert(0, str(project))
    from scripts.run_all import main as run_main

    return int(run_main())


if __name__ == "__main__":
    raise SystemExit(main())
