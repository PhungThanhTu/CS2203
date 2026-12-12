"""Per-bin calibration of one checkpoint, for explaining the ECE number."""

import sys

import torch

sys.path.insert(0, ".")
from web.api import dataset, imaging, models  # noqa: E402

for model_id in ("adacm-100", "adacm-4000"):
    rows = dataset.test_index(100)
    probs, gold = [], []
    for i in range(0, len(rows), 128):
        chunk = rows[i:i + 128]
        tensors = [imaging.tensor_from_bytes(
            dataset.image_bytes(100, "test", r["idx"])) for r in chunk]
        probs.extend(models.probs_for(model_id, tensors))
        gold.extend(r["label"] for r in chunk)

    bins = [[0, 0.0, 0] for _ in range(10)]
    for p, g in zip(probs, gold):
        c = max(p)
        pred = p.index(c)
        b = min(int(c * 10), 9)
        bins[b][0] += 1
        bins[b][1] += c
        bins[b][2] += int(pred == g)

    n = len(gold)
    ece = 0.0
    print(f"\n{model_id}  n={n}")
    print(f"{'bin':>10} {'n':>5} {'conf':>6} {'acc':>6} {'gap':>7} {'weight':>7}")
    for i, (count, csum, correct) in enumerate(bins):
        if not count:
            continue
        conf = csum / count
        acc = correct / count
        w = count / n
        ece += w * abs(acc - conf)
        print(f"{i/10:.1f}-{(i+1)/10:.1f} {count:5d} {conf:6.3f} {acc:6.3f} "
              f"{acc - conf:+7.3f} {w:7.3f}")
    print(f"ECE = {ece:.3f}")
