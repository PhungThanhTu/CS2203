"""Warm the API caches: download the checkpoints, build margins and metrics.

Run once before a demo so the first page load is not waiting on a download or
on thousands of forward passes.

    python -m web.api.warmup
"""

import json
import time

from . import dataset, imaging, models
from .config import BUDGETS, CACHE_DIR, CLASSES


def frozen_metrics():
    cache = CACHE_DIR / "frozen_metrics.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    rows = dataset.test_index(100)
    probs, gold = [], []
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        tensors = [imaging.tensor_from_bytes(
            dataset.image_bytes(100, "test", r["idx"])) for r in chunk]
        probs.extend(models.probs_for("msceleb", tensors))
        gold.extend(r["label"] for r in chunk)

    pred = [max(range(len(p)), key=lambda i: p[i]) for p in probs]
    conf = [max(p) for p in probs]
    n = len(gold)
    acc = sum(int(p == g) for p, g in zip(pred, gold)) / n

    f1s = []
    for c in range(len(CLASSES)):
        tp = sum(1 for p, g in zip(pred, gold) if p == c and g == c)
        fp = sum(1 for p, g in zip(pred, gold) if p == c and g != c)
        fn = sum(1 for p, g in zip(pred, gold) if p != c and g == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)

    bins = [[0, 0.0, 0] for _ in range(10)]
    for c, p, g in zip(conf, pred, gold):
        idx = min(int(c * 10), 9)
        bins[idx][0] += 1
        bins[idx][1] += c
        bins[idx][2] += int(p == g)
    ece = 0.0
    for count, conf_sum, correct in bins:
        if count:
            ece += (count / n) * abs(correct / count - conf_sum / count)

    out = {
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(sum(f1s) / len(f1s) * 100, 2),
        "ece_10bin": round(ece, 3),
        "mean_conf_correct": round(
            sum(c for c, p, g in zip(conf, pred, gold) if p == g)
            / max(1, sum(1 for p, g in zip(pred, gold) if p == g)), 3),
        "mean_conf_wrong": round(
            sum(c for c, p, g in zip(conf, pred, gold) if p != g)
            / max(1, sum(1 for p, g in zip(pred, gold) if p != g)), 3),
    }
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    for budget in BUDGETS:
        for family in ("adacm", "blur", "supervised"):
            model_id = f"{family}-{budget}" if family != "blur" else \
                f"adacm-blur-{budget}"
            t = time.time()
            models._checkpoint(model_id)
            print(f"{model_id:<20} {time.time() - t:5.1f}s")
        for family in ("adacm", "blur"):
            model_id = f"adacm-{budget}" if family == "adacm" else \
                f"adacm-blur-{budget}"
            t = time.time()
            table = models.margins(model_id)
            bars = " ".join(f"{k[:3]}={v['threshold']:.3f}"
                            for k, v in table.items())
            print(f"margins {model_id:<12} {time.time() - t:5.1f}s  {bars}")

    t = time.time()
    models._class_means()
    print(f"frozen means     {time.time() - t:5.1f}s")
    t = time.time()
    m = frozen_metrics()
    print(f"frozen metrics   {time.time() - t:5.1f}s  "
          f"acc={m['accuracy']} macroF1={m['macro_f1']} ece={m['ece_10bin']}")


if __name__ == "__main__":
    main()
