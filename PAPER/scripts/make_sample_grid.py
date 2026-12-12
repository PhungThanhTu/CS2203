"""Build the 7-class sample grid used on the title slide.

Picks one random image per class from the labelled training subset (400-label
budget, seed 5) and saves a single-row figure.

Usage: python PAPER/scripts/make_sample_grid.py
"""

import os
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "PIPELINE"))
from utils import EMOTIONS, list_split, split_labeled  # noqa: E402


def main():
    train = list_split("train")
    labelled, _ = split_labeled(train, 400, seed=5)

    by_class = {}
    for path, label in labelled:
        by_class.setdefault(label, []).append(path)

    rng = random.Random(0)
    picks = [(rng.choice(sorted(by_class[c])), c) for c in range(7)]

    fig, axes = plt.subplots(1, 7, figsize=(15.5, 2.7))
    for ax, (path, label) in zip(axes, picks):
        ax.imshow(Image.open(path).convert("RGB"), interpolation="lanczos")
        ax.set_title(EMOTIONS[label], fontsize=14)
        ax.axis("off")
    fig.tight_layout()

    os.makedirs(str(ROOT / "presentation"), exist_ok=True)
    out = str(ROOT / "presentation" / "rafdb_7classes.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("Saved", out)
    for path, label in picks:
        print(f"{EMOTIONS[label]:>9}  {path}")


if __name__ == "__main__":
    main()
