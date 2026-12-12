"""How loud is the model when it is right versus wrong."""

import sys

import torch

sys.path.insert(0, ".")
from web.api import dataset, imaging, models  # noqa: E402

rows = dataset.test_index(100)
for model_id in ("adacm-100", "adacm-4000"):
    probs, gold = [], []
    for i in range(0, len(rows), 128):
        chunk = rows[i:i + 128]
        tensors = [imaging.tensor_from_bytes(
            dataset.image_bytes(100, "test", r["idx"])) for r in chunk]
        probs.extend(models.probs_for(model_id, tensors))
        gold.extend(r["label"] for r in chunk)

    conf = [max(p) for p in probs]
    pred = [p.index(c) for p, c in zip(probs, conf)]
    right = [c for c, p, g in zip(conf, pred, gold) if p == g]
    wrong = [(c, p) for c, p, g in zip(conf, pred, gold) if p != g]
    table = models.margins(int(model_id.split("-")[1]))
    over = sum(1 for c, p in wrong
               if c >= table[models.CLASSES[p]]["threshold"])
    print(f"{model_id}: n={len(gold)} acc={len(right)/len(gold):.3f}")
    print(f"  mean conf correct {sum(right)/len(right):.3f} (n={len(right)})")
    print(f"  mean conf wrong   {sum(c for c, _ in wrong)/len(wrong):.3f} "
          f"(n={len(wrong)})")
    for thr in (0.8, 0.9, 0.95, 0.97):
        share = sum(1 for c, _ in wrong if c >= thr) / len(wrong)
        count = sum(1 for c in right if c >= thr) / len(right)
        print(f"  >= {thr:.2f}: {share*100:5.1f}% of mistakes, "
              f"{count*100:5.1f}% of correct ones")
    print(f"  mistakes above their own class margin: "
          f"{over}/{len(wrong)} = {over/len(wrong)*100:.1f}%")
