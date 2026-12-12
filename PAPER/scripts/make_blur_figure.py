"""Illustration of the blur augmentation added to the strong view.

The panels show the same training crop at three blur levels, with no other
augmentation, so that the blur is the only difference. The second row zooms on
the eyes, where the effect is easiest to see.
"""

import os
import random
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "PAPER" / "figures" / "blur.png")
SRC = str(ROOT / "data" / "rafdb" / "DATASET" / "train" / "5" /
          "train_07400_aligned.jpg")
SIZE = 224
PAD = 8
SIGMAS = [0.0, 0.5, 1.0]
ZOOM = (48, 56, 176, 184)      # eye region on the 224 view


def main():
    img = Image.open(SRC).convert("RGB")
    base = img.resize((SIZE, SIZE), Image.BILINEAR)
    canvas = ImageOps.expand(base, border=PAD, fill=(0, 0, 0))
    view = canvas.crop((PAD, PAD, PAD + SIZE, PAD + SIZE))

    fig, axes = plt.subplots(2, 3, figsize=(3.35, 2.45))
    labels = ["(a) no blur", "(b) $\\sigma=0.5$", "(c) $\\sigma=1.0$"]
    for col, (sigma, label) in enumerate(zip(SIGMAS, labels)):
        panel = view if sigma == 0 else view.filter(
            ImageFilter.GaussianBlur(radius=sigma))
        axes[0, col].imshow(panel)
        axes[0, col].set_title(label, fontsize=7.0, pad=2.5)

        zoom = panel.crop(ZOOM).resize((SIZE, SIZE), Image.LANCZOS)
        axes[1, col].imshow(zoom)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
            spine.set_linewidth(0.6)

    fig.tight_layout(pad=0.25, w_pad=0.4, h_pad=0.5)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
