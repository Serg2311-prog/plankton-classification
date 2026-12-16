"""Visual comparison of morphological operations. Not a classification experiment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import read_image
from src.utils import display_name, get_root, setup_matplotlib

EXAMPLES = {
    "Leegaardiella_ovalis": "IFCB1_2006_280_015132_02191",
    "Mesodinium_sp": "IFCB1_2006_171_030733_04222",
    "amoeba": "IFCB1_2006_270_172914_00647",
}


def variants(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    operations = {
        "erosion": cv2.erode(gray, kernel, iterations=1),
        "dilation": cv2.dilate(gray, kernel, iterations=1),
        "opening": cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel),
        "closing": cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel),
    }
    output = [("исходное", image)]
    for name, transformed in operations.items():
        output.append((name, cv2.cvtColor(transformed, cv2.COLOR_GRAY2RGB)))
    return output


def main() -> None:
    setup_matplotlib()
    root = get_root()
    manifest = pd.read_csv(root / "data" / "manifest.csv").set_index("image_id")
    columns = ["исходное", "erosion", "dilation", "opening", "closing"]
    fig, axes = plt.subplots(len(EXAMPLES), len(columns), figsize=(11.5, 6.6))
    for row, (class_name, image_id) in enumerate(EXAMPLES.items()):
        path = root / "data" / "raw" / manifest.loc[image_id, "relative_path"]
        panels = variants(read_image(str(path)))
        for column, (title, image) in enumerate(panels):
            axes[row, column].imshow(image)
            axes[row, column].set_axis_off()
            if row == 0:
                axes[row, column].set_title(title)
        axes[row, 0].set_ylabel(display_name(class_name))
    fig.suptitle("Морфология, эллиптическое ядро 3×3, одна итерация. Не эксперимент качества.")
    destination = root / "artifacts" / "figures" / "morphology_preview.png"
    fig.savefig(destination)
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
