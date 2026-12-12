"""Build the problem-statement figure: RAF-DB samples, class imbalance, label budgets."""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET = str(ROOT / "data" / "rafdb" / "DATASET")
CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
SHORT = ["Surp.", "Fear", "Disg.", "Happ.", "Sad.", "Anger", "Neut."]
BUDGETS = [100, 400, 2000, 4000]
OUT = str(ROOT / "PAPER" / "figures" / "problem.png")


def quotas(n):
    fear = min(n // 10, 250)
    others = (n - fear) // 6
    q = [others] * 7
    q[1] = fear
    q[2] += n - sum(q)
    return q


def class_files(cls_idx):
    d = os.path.join(DATASET, "train", str(cls_idx + 1))
    return sorted(os.path.join(d, f) for f in os.listdir(d))


def main():
    rng = np.random.RandomState(0)
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.28)

    # (a) sample grid: some images labelled, most unlabelled
    ax = fig.add_subplot(gs[0, :])
    n_rows, n_cols = 2, 7
    labelled = {0, 4, 9}  # sparse annotation, as in the missing-label setting
    k = 0
    for r in range(n_rows):
        for c in range(n_cols):
            files = class_files(c)
            path = files[rng.randint(len(files))]
            img = Image.open(path).convert("RGB").resize((120, 120))
            arr = np.asarray(img).astype(np.float32)
            is_lab = k in labelled
            if not is_lab:
                # dim and desaturate unlabelled faces so the label sparsity reads at a glance
                grey = arr.mean(axis=2, keepdims=True)
                arr = 0.25 * arr + 0.75 * grey
                arr = 0.72 * arr
            ax.imshow(arr.astype(np.uint8), extent=(c, c + 1, n_rows - 1 - r, n_rows - r))
            colour = "#2a9d3f" if is_lab else "#8d9399"
            ax.add_patch(Rectangle((c + 0.015, n_rows - 1 - r + 0.015), 0.97, 0.97,
                                   fill=False, edgecolor=colour,
                                   lw=3.0 if is_lab else 1.2))
            tag = SHORT[c] if is_lab else "?"
            ax.text(c + 0.5, n_rows - 1 - r + 0.10, tag, ha="center", va="bottom",
                    fontsize=7.5 if is_lab else 10, color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc=colour, ec="none"))
            k += 1
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(a) RAF-DB samples with missing labels", fontsize=10)
    ax.text(0.0, -0.13,
            "green frame + class name: annotated      dimmed: unlabelled (label withheld)",
            transform=ax.transAxes, fontsize=8, color="#444444")

    # (b) training-set class imbalance
    ax = fig.add_subplot(gs[1, :])
    counts = [len(class_files(c)) for c in range(7)]
    bars = ax.bar(range(7), counts, color="#4c72b0")
    ax.set_xticks(range(7))
    ax.set_xticklabels(SHORT, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("#training images")
    ax.set_title("(b) Class imbalance (12,271 images)", fontsize=10)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, str(v), ha="center", fontsize=6.5)
    ax.set_ylim(0, max(counts) * 1.13)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
