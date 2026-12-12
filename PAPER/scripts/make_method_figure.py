"""Vertical, single-column schematic of one Ada-CM training iteration."""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = str(ROOT / "PAPER" / "figures" / "method.png")

STUDENT = ("#dce9f7", "#4f7fbf")
GATE = ("#fdeacb", "#c98a2e")
LOSS = ("#e2f2e4", "#5b9e63")
DATA = ("#f2f2f2", "#8c8c8c")
TEACH = ("#ece7f6", "#7a6aa8")


def rbox(ax, x, y, w, h, text, colors, fs=6.8, lw=0.9, weight="normal"):
    fc, ec = colors
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                           lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=3, linespacing=1.3, fontweight=weight)


def arrow(ax, a, b, color="#555555", ls="-", lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                 lw=lw, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=1))


def dashed_path(ax, pts, color, lw=0.9):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=(0, (3, 2)), zorder=1)
    arrow(ax, pts[-2], pts[-1], color=color, ls=(0, (3, 2)), lw=lw)


def main():
    fig, ax = plt.subplots(figsize=(3.6, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(10, 160)
    ax.axis("off")

    # --- unlabelled branch ----------------------------------------------
    rbox(ax, 30, 148, 40, 9, "unlabelled image $x$", DATA, fs=7.2)
    rbox(ax, 3, 131, 44, 9, "weak view $x^{w_1}$", STUDENT)
    rbox(ax, 53, 131, 44, 9, "weak view $x^{w_2}$", STUDENT)
    arrow(ax, (44, 148), (25, 140))
    arrow(ax, (56, 148), (75, 140))

    rbox(ax, 18, 115, 64, 10, "ResNet-18 $f_\\theta$\n(shared weights)", STUDENT, fs=7.0)
    arrow(ax, (25, 131), (36, 125))
    arrow(ax, (75, 131), (64, 125))

    rbox(ax, 12, 98, 76, 12,
         "$\\bar{p}=\\frac{1}{2}(p_1+p_2)$\n"
         "$\\hat{y}=\\arg\\max\\bar{p}$\n$c=\\bar{p}_{\\hat{y}}$", STUDENT, fs=7.0)
    arrow(ax, (50, 115), (50, 110))

    rbox(ax, 26, 84, 48, 9,
         "per-class margin\n$c \\geq T_{\\hat{y}}$", GATE, fs=7.0, weight="bold")
    arrow(ax, (50, 98), (50, 93))

    # --- accept / reject, side by side ----------------------------------
    rbox(ax, 2, 64, 46, 14,
         "accept\nstrong view $x^{s}$\n"
         "$\\mathcal{L}_u=\\mathrm{CE}(\\cdot,\\hat{y})$", LOSS, fs=6.4)
    rbox(ax, 52, 64, 46, 14,
         "reject\nfeatures $z^{w_1},z^{w_2}$\n"
         "$\\mathcal{L}_{con}=\\mathrm{SupCon}$", LOSS, fs=6.4)
    arrow(ax, (40, 84), (25, 78), color=LOSS[1])
    arrow(ax, (60, 84), (75, 78), color=LOSS[1])
    for tx, ty, lab in ((31.5, 81.4, "yes"), (68.5, 81.4, "no")):
        ax.text(tx, ty, lab, fontsize=6.2, color=LOSS[1], ha="center",
                va="center", zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    # --- teacher and margin band ----------------------------------------
    rbox(ax, 2, 46, 34, 10, "labelled set $\\mathcal{S}$\n$(x,y)$, $|\\mathcal{S}|=M$",
         DATA, fs=6.4)
    rbox(ax, 40, 44, 58, 16,
         "EMA teacher $f_{\\theta^\\prime}$\n(slow copy of $\\theta$)\n"
         "$\\theta^\\prime\\leftarrow0.999\\,\\theta^\\prime+0.001\\,\\theta$",
         TEACH, fs=6.2)
    arrow(ax, (36, 53), (40, 53))

    rbox(ax, 2, 20, 96, 18,
         "$T_c=\\max\\left(\\frac{0.97\\,\\bar{c}_c}{1+e^{-\\epsilon}},\\;0.8\\right)$\n"
         "$\\bar{c}_c$: mean confidence of correct\n"
         "labelled samples of class $c$", GATE, fs=6.6)
    arrow(ax, (69, 44), (69, 38))

    # margins feed the gate, routed outside the boxes (dashed)
    dashed_path(ax, [(98, 29), (99.3, 29), (99.3, 88.5), (74, 88.5)], GATE[1])

    ax.text(50, 15.5, "dashed: margins are recomputed every epoch",
            fontsize=5.6, color="#777777", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
