"""The fourteen RandAugment operations, each applied to the same face.

The released implementation samples a random strength; here every operation
uses the same point of its own range (0.75 of the way from the minimum to the
maximum) so the panels are comparable. Cutout is the always-on extra step.
"""

import os
import sys
from pathlib import Path

from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import PIPELINE.utils as U  # noqa: E402

OUT = str(ROOT / "PAPER" / "figures" / "randaug.png")
SRC = str(ROOT / "data" / "rafdb" / "DATASET" / "train" / "4" /
          "train_00021_aligned.jpg")
FRACTION = 0.75

NICE = {
    "_autocontrast": "autocontrast",
    "_brightness": "brightness",
    "_color": "colour",
    "_contrast": "contrast",
    "_equalize": "equalize",
    "_identity": "identity",
    "_posterize": "posterize",
    "_rotate": "rotate",
    "_sharpness": "sharpness",
    "_shear_x": "shear x",
    "_shear_y": "shear y",
    "_solarize": "solarize",
    "_translate_x": "translate x",
    "_translate_y": "translate y",
}


def main():
    img = Image.open(SRC).convert("RGB").resize((224, 224), Image.BILINEAR)
    panels = [("original", img)]
    for op, lo, hi in U.ReferenceRandAugment.OPS:
        value = lo + (hi - lo) * FRACTION
        panels.append((NICE.get(op.__name__, op.__name__.strip("_")),
                       op(img.copy(), value)))
    panels.append(("cutout", U._cutout(img.copy(), 0.25)))

    cols, rows = 4, 4
    fig, axes = plt.subplots(rows, cols, figsize=(3.35, 4.05))
    for ax, (name, im) in zip(axes.flat, panels):
        ax.imshow(im)
        ax.set_title(name, fontsize=5.6, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#bbbbbb")
            spine.set_linewidth(0.6)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")

    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.6)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT, len(panels), "panels")


if __name__ == "__main__":
    main()
