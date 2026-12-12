"""Confusion matrices of the two arms at the four label budgets (Figure 6).

One run per budget (seed 5), raw counts: every panel sums to the 3,068 test
images and nothing is normalised. Rows are the true class, columns the
prediction; the two columns of the figure are the two arms.
"""

import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from web.api import dataset, imaging  # noqa: E402
from web.api.config import CLASSES  # noqa: E402
from web.api.models import AdaCM, DEVICE  # noqa: E402

OUT = str(ROOT / "PAPER" / "figures" / "confusion.png")
BUDGETS = [100, 400, 2000, 4000]
SEED = 5
ARMS = [("Ada-CM", str(ROOT / "outputs" / "refaug")),
        ("$+$ blur", str(ROOT / "outputs" / "aug" / "blur1"))]


def confusion(run_dir, budget, seed):
    ckpt = torch.load(os.path.join(run_dir, f"n{budget}_seed{seed}", "last.pt"),
                      map_location="cpu", weights_only=False)
    net = AdaCM()
    net.load_state_dict(ckpt.get("ema_state_dict") or ckpt["state_dict"])
    net.eval().to(DEVICE)

    rows = dataset.test_index(100)
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for i in range(0, len(rows), 128):
        chunk = rows[i:i + 128]
        tensors = [imaging.tensor_from_bytes(
            dataset.image_bytes(100, "test", r["idx"])) for r in chunk]
        x = torch.stack(tensors).to(DEVICE)
        with torch.no_grad():
            logits, _ = net(x)
        for r, p in zip(chunk, logits.argmax(1).cpu().numpy()):
            cm[r["label"], p] += 1
    return cm


def main():
    mats = [[confusion(run_dir, b, SEED) for b in BUDGETS] for _, run_dir in ARMS]
    vmax = max(float(m.max()) for row in mats for m in row)
    for c, (name, _) in enumerate(ARMS):
        for r, budget in enumerate(BUDGETS):
            cm = mats[c][r]
            print(f"{name:<8} M={budget:<5} n={int(cm.sum())} "
                  f"acc={np.trace(cm) / cm.sum() * 100:.2f}")

    fig, axes = plt.subplots(len(BUDGETS), 2, figsize=(3.3, 6.0))
    for r, budget in enumerate(BUDGETS):
        for c, (name, _) in enumerate(ARMS):
            ax = axes[r, c]
            cm = mats[c][r]
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
            acc = np.trace(cm) / cm.sum() * 100
            ax.set_xticks(range(len(CLASSES)))
            ax.set_yticks(range(len(CLASSES)))
            ax.set_xticklabels([k[:3] for k in CLASSES], fontsize=4.4,
                               rotation=90)
            ax.set_yticklabels([k[:3] for k in CLASSES] if c == 0 else [],
                               fontsize=4.6)
            ax.tick_params(length=0)
            if r == 0:
                ax.set_title(f"{name}\nacc {acc:.1f}%", fontsize=5.6, pad=2.5)
            else:
                ax.set_title(f"acc {acc:.1f}%", fontsize=5.0, pad=1.8)
            if c == 0:
                ax.set_ylabel(f"{budget}", fontsize=5.6, labelpad=2)
            if r == len(BUDGETS) - 1:
                ax.set_xlabel("predicted", fontsize=5.2, labelpad=1.5)
            for i in range(len(CLASSES)):
                for j in range(len(CLASSES)):
                    count = int(cm[i, j])
                    if count == 0:
                        continue
                    ax.text(j, i, f"{count:d}", ha="center", va="center",
                            fontsize=4.4,
                            color="white" if count > 0.55 * vmax else "#333333")

    fig.tight_layout(pad=0.3, w_pad=0.5, h_pad=0.6)
    fig.text(0.004, 0.5, "true", rotation=90, va="center", ha="center",
             fontsize=5.4)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
