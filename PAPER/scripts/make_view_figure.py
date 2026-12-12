"""Visual example of the weak and strong views (Fig. 3).

Panel (a) shows the resized image with the 8-pixel padding and the crop window
that the weak pipeline draws; panels (b) and (c) are two weak views taken from
that canvas; panel (d) is the strong view produced by the released RandAugment
plus its always-on Cutout.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import PIPELINE.utils as U  # noqa: E402
from PIPELINE.utils import ReferenceRandAugment  # noqa: E402

OUT = str(ROOT / "PAPER" / "figures" / "views.png")
SRC = str(ROOT / "data" / "rafdb" / "DATASET" / "train" / "4" /
          "train_00018_aligned.jpg")

SIZE = 224
PAD = 8
EXTREME = {"_solarize", "_posterize"}
GEOMETRIC = {"_rotate", "_shear_x", "_shear_y", "_translate_x", "_translate_y"}


class TracedRandAugment(ReferenceRandAugment):
    """The released RandAugment, recording which operations it drew."""

    def __call__(self, img):
        self.names = []
        for op, lo, hi in random.choices(self.OPS, k=self.n):
            self.names.append(op.__name__)
            img = op(img, lo + (hi - lo) * random.random())
        return U._cutout(img, random.random() * 0.5)


def padded(img):
    return ImageOps.expand(img, border=PAD, fill=(0, 0, 0))


def crop_window(canvas, i, j):
    return canvas.crop((i, j, i + SIZE, j + SIZE))


def strong_view(img, seed):
    """One draw of the strong pipeline, kept only if the face survives."""
    state = random.getstate()
    np_state = np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    aug = TracedRandAugment(3, 5)
    out = aug(img)
    random.setstate(state)
    np.random.set_state(np_state)
    dark = float((np.asarray(out).mean(axis=2) < 12).mean())
    return out, dark, aug.names


def main():
    rng = random.Random(3)
    img = Image.open(SRC).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)

    # --- panel (a): padded input and the window of the first weak view -----
    base = padded(img)
    i1, j1 = 3, 13          # a draw that shifts the window by 5 px
    i2, j2 = 14, 6
    weak1 = crop_window(base, i1, j1).transpose(Image.FLIP_LEFT_RIGHT)
    weak2 = crop_window(base, i2, j2)

    # --- panel (d): strong view -------------------------------------------
    # Illustrative draw: the median one among the draws that keep the face
    # intact and avoid the solarise/posterise extremes.
    ref = np.asarray(img).astype(float)
    pool = []
    for s in range(1, 400):
        out, dark, names = strong_view(img, s)
        arr = np.asarray(out).astype(float)
        chroma = float((arr.max(axis=2) - arr.min(axis=2)).mean())
        if (dark < 0.001 and chroma > 12.0
                and not set(names) & EXTREME):
            pool.append((float(np.abs(arr - ref).mean()), s, out, names))
    if not pool:
        raise RuntimeError("no usable strong-view draw")
    pool.sort(key=lambda t: t[0])
    _, seed, out, names = pool[len(pool) // 2]
    strong = crop_window(padded(out), 4, 12)

    # --- figure ------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(2.95, 3.05))
    panels = [
        (axes[0, 0], base, "(a) padding + crop window"),
        (axes[0, 1], weak1, "(b) weak view 1 (crop, flip)"),
        (axes[1, 0], weak2, "(c) weak view 2 (crop)"),
        (axes[1, 1], strong, "(d) strong view (RandAugment)"),
    ]
    for ax, im, title in panels:
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#999999")
            spine.set_linewidth(0.6)
        ax.set_title(title, fontsize=7.4, pad=2.0)

    axes[0, 0].add_patch(Rectangle((i1 - 0.5, j1 - 0.5), SIZE, SIZE, fill=False,
                                   edgecolor="#ffd400", linewidth=1.3,
                                   linestyle=(0, (4, 2))))
    axes[0, 0].text(i1 + 14, j1 + 40, "$224\\times224$", fontsize=7.2,
                    color="#ffd400", ha="left", va="top")

    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.9)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT, "strong seed", seed, names)


if __name__ == "__main__":
    main()
