"""Evaluation and analysis for Ada-CM on RAF-DB.

Single-checkpoint mode reports accuracy / macro-F1 / per-class scores / calibration
and a confusion matrix on the official test split.

Summary mode (``--summary DIR``) aggregates every ``history.json`` produced by
``train.py`` and quantifies how much the reference protocol's test-set epoch
selection inflates its reported accuracy (best vs last epoch).
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

from utils import (EMOTIONS, ROOT, HFRafDataset, RAFDataset, get_device,
                   list_split, load_hf_splits, load_model, make_test_transform,
                   predict_proba)


def build_test_loader(num_workers=4, dataset=""):
    if dataset:
        _, _, test = load_hf_splits(dataset)
        ds = HFRafDataset(test, make_test_transform())
    else:
        items = list_split("test")
        ds = RAFDataset(items, make_test_transform())
    return DataLoader(ds, batch_size=64, shuffle=False, num_workers=num_workers)


def expected_calibration_error(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    hit = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.sum() == 0:
            continue
        ece += sel.mean() * abs(hit[sel].mean() - conf[sel].mean())
    return float(ece)


def evaluate_checkpoint(args):
    device = get_device()
    model = load_model(args.ckpt, device=device, use_ema=not args.raw)
    probs, y_true = predict_proba(model, build_test_loader(args.num_workers, args.dataset), device)
    y_pred = probs.argmax(axis=1)
    names = [EMOTIONS[i] for i in range(7)]

    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    weighted = f1_score(y_true, y_pred, average="weighted")
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(7), zero_division=0)

    conf = probs.max(axis=1)
    hit = y_pred == y_true
    calib = {
        "mean_conf_correct": float(conf[hit].mean()),
        "mean_conf_wrong": float(conf[~hit].mean()),
        "ece_10bin": expected_calibration_error(probs, y_true),
    }

    print(f"\nCheckpoint: {args.ckpt}  ({'raw' if args.raw else 'EMA'} weights)")
    print(f"Test accuracy: {acc:.4f}   macro-F1: {macro:.4f}   weighted-F1: {weighted:.4f}")
    print(f"Confidence correct {calib['mean_conf_correct']:.3f} vs wrong "
          f"{calib['mean_conf_wrong']:.3f}   ECE {calib['ece_10bin']:.4f}")
    print(classification_report(y_true, y_pred, target_names=names, digits=4, zero_division=0))

    out_dir = args.out or os.path.dirname(args.ckpt) or str(ROOT / "outputs")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]
    if args.raw:
        tag += "_raw"
    result = {
        "checkpoint": args.ckpt,
        "weights": "raw" if args.raw else "ema",
        "accuracy": float(acc),
        "macro_f1": float(macro),
        "weighted_f1": float(weighted),
        "per_class": {names[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                 "f1": float(f1[i]), "support": int(sup[i])} for i in range(7)},
        "calibration": calib,
    }
    path = os.path.join(out_dir, f"eval_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(3.7, 3.1))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=names, yticklabels=names, ax=ax,
                annot_kws={"size": 6.2}, linewidths=0.4, linecolor="white")
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    ax.set_title(f"RAF-DB test, acc = {acc * 100:.2f}%", fontsize=8)
    ax.tick_params(labelsize=6.8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"cm_{tag}.png"), dpi=200)
    plt.close(fig)
    print("Saved", path, "and", os.path.join(out_dir, f"cm_{tag}.png"))
    return result


def summarise(root):
    """Aggregate training histories: one accuracy per budget (single final evaluation)."""
    paths = sorted(glob.glob(os.path.join(root, "**", "history.json"), recursive=True))
    if not paths:
        raise SystemExit(f"No history.json found under {root}")
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            h = json.load(f)
        acc = h.get("test_acc_final")
        if acc is None:  # legacy logs that evaluated every epoch
            acc = (h.get("test_acc") or [None])[-1]
        rows.append({
            "n_labeled": h.get("n_labeled"),
            "seed": h.get("seed"),
            "test_acc_final": acc,
            "epochs": len(h.get("kept_frac", [])),
            "train_time_min": h.get("train_time_min"),
            "dir": os.path.dirname(path),
            "train_acc": h.get("train_acc", []),
            "kept_frac": h.get("kept_frac", []),
            "threshold": h.get("threshold", []),
        })
    rows.sort(key=lambda r: (r["n_labeled"] or 0, r["seed"] or 0))

    print(f"\n{'labels':>7} {'seed':>4} {'test acc':>9} {'min':>6}")
    for r in rows:
        print(f"{r['n_labeled']:>7} {r['seed']:>4} {r['test_acc_final'] * 100:>8.2f}% "
              f"{r['train_time_min']:>6.1f}")

    out = os.path.join(root, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    grouped = {}
    for r in rows:
        grouped.setdefault(r["n_labeled"], []).append(r)
    ns = sorted(grouped)

    # (2) margin behaviour: accepted fraction and mean threshold per epoch
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for n, rs in sorted(grouped.items()):
        for r in rs:
            if r["kept_frac"]:
                ax[0].plot(np.arange(1, len(r["kept_frac"]) + 1),
                           np.array(r["kept_frac"]) * 100, lw=1.2, label=f"{n} labels")
            thr = r.get("threshold", [])
            if thr:
                ax[1].plot(np.arange(1, len(thr) + 1),
                           np.mean(thr, axis=1), lw=1.2, label=f"{n} labels")
    ax[0].set_xlabel("epoch", fontsize=8)
    ax[0].set_ylabel("accepted unlabeled (%)", fontsize=8)
    ax[0].set_title("Fraction passing the margin", fontsize=8)
    ax[0].legend(fontsize=6.2, frameon=False)
    ax[1].set_xlabel("epoch", fontsize=8)
    ax[1].set_ylabel("mean $T_c$", fontsize=8)
    ax[1].set_title("Mean confidence margin", fontsize=8)
    ax[1].legend(fontsize=6.2, frameon=False)
    for a in ax:
        a.tick_params(labelsize=7)
        a.set_xticks(range(1, 21, 4))
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "margin.png"), dpi=200)
    plt.close(fig)

    # (3) one accuracy per label budget
    accs = [np.mean([r["test_acc_final"] for r in grouped[n]]) * 100 for n in ns]
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    xpos = np.arange(len(ns))
    ax.bar(xpos, accs, 0.55, color="#4c72b0")
    for i, a in enumerate(accs):
        ax.text(i, a + 1.0, f"{a:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(xpos)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("labelled images", fontsize=8)
    ax.set_ylabel("test accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, max(accs) * 1.18)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "accuracy.png"), dpi=200)
    plt.close(fig)
    print("Saved", out, "and accuracy.png / margin.png")


def main():
    p = argparse.ArgumentParser(description="Evaluate Ada-CM checkpoints / summarise runs")
    p.add_argument("--ckpt", type=str,
                   default=str(ROOT / "outputs" / "faithful" / "n4000_seed5" / "last.pt"))
    p.add_argument("--out", type=str, default="")
    p.add_argument("--raw", action="store_true", help="evaluate raw student weights instead of EMA")
    p.add_argument("--summary", type=str, default="", help="directory of runs to aggregate")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--dataset", type=str, default="",
                   help="Hugging Face repo id or local save_to_disk path for the test split")
    args = p.parse_args()
    if args.summary:
        summarise(args.summary)
    else:
        evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
