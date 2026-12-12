"""Build and push the four RAF-DB semi-supervised splits to the Hugging Face Hub.

Each repository contains three parquet files:
  labeled.parquet    M images with a label
  unlabeled.parquet  N - M images, label = -1
  test.parquet       the official 3,068-image test split

Schema: image (binary JPEG), label (int64), path (string, relative to the
RAF-DB root). The split is the one used in the experiments:
`split_labeled(train, M, seed=5)` (fear = M/10 capped at 250, the rest shared).

Usage:
    python tools/make_hf_datasets.py            # build locally, then push
    python tools/make_hf_datasets.py --local    # build locally only
"""

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PIPELINE"))

import pyarrow as pa
import pyarrow.parquet as pq

from utils import EMOTIONS, list_split, split_labeled  # noqa: E402

BUDGETS = [100, 400, 2000, 4000]
PREFIX = "phungthanhtu/rafdb-fer-ssl"
NAMES = [EMOTIONS[i] for i in range(7)]

CARD = """---
license: other
license_name: raf-db-research
task_categories:
- image-classification
tags:
- facial-expression-recognition
- semi-supervised
- raf-db
---

# RAF-DB semi-supervised split (M = {m})

Derived from RAF-DB (Li et al., 2017). **Research use only**; the original
RAF-DB license applies.

Files (parquet, columns `image` (JPEG bytes), `label` (int64), `path`):

| file | images | labels |
|---|---:|---|
| `labeled.parquet` | {m} | 0..6 |
| `unlabeled.parquet` | {unlabelled} | all **-1** |
| `test.parquet` | {test} | 0..6 |

- Split seed: 5.
- Per-class quota: fear = `M/10` capped at 250; the other six classes share
  the remaining budget.
- Class order: {names}.
- The `test` split is the official RAF-DB test split, identical across budgets.

Label budgets: {budgets}.

Load with pyarrow:

```python
import pyarrow.parquet as pq
t = pq.read_table("labeled.parquet")
```
"""


def build_parquet(items, path, with_label=True):
    images, labels, rel = [], [], []
    for p, y in items:
        with open(p, "rb") as f:
            images.append(f.read())
        labels.append(int(y) if with_label else -1)
        rel.append(os.path.relpath(p, str(ROOT / "data" / "rafdb" / "DATASET"))
                   .replace("\\", "/"))
    table = pa.table({
        "image": pa.array(images, type=pa.binary()),
        "label": pa.array(labels, type=pa.int64()),
        "path": pa.array(rel, type=pa.string()),
    })
    pq.write_table(table, path, compression="zstd")
    return len(items)


def push_folder(api, folder, repo, private, attempts=4):
    from huggingface_hub import HfApi  # noqa: F401
    last = None
    for i in range(attempts):
        try:
            api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
            api.upload_folder(folder_path=folder, repo_id=repo, repo_type="dataset")
            return
        except Exception as e:  # network resets are common on this host
            last = e
            print(f"  push attempt {i + 1} failed: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(5 * (i + 1))
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="build locally, do not push")
    ap.add_argument("--private", action="store_true", default=True)
    ap.add_argument("--public", dest="private", action="store_false")
    args = ap.parse_args()

    train = list_split("train")
    test = list_split("test")
    print(f"train={len(train)} test={len(test)}")

    api = None
    if not args.local:
        from huggingface_hub import HfApi
        api = HfApi()

    for m in BUDGETS:
        labelled, unlabelled = split_labeled(train, m, seed=5)
        folder = str(ROOT / "data" / "hf" / f"rafdb-fer-ssl-{m}")
        os.makedirs(folder, exist_ok=True)
        n1 = build_parquet(labelled, os.path.join(folder, "labeled.parquet"))
        n2 = build_parquet(unlabelled, os.path.join(folder, "unlabeled.parquet"), False)
        n3 = build_parquet(test, os.path.join(folder, "test.parquet"))
        print(f"M={m}: labeled={n1} unlabeled={n2} test={n3} -> {folder}")

        card = CARD.format(m=m, unlabelled=n2, test=n3,
                           names=", ".join(NAMES), budgets=", ".join(map(str, BUDGETS)))
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
            f.write(card)

        manifest = {
            "budget": m, "seed": 5, "labeled": n1, "unlabeled": n2, "test": n3,
            "class_order": NAMES,
        }
        with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        if args.local:
            continue

        repo = f"{PREFIX}-{m}"
        push_folder(api, folder, repo, args.private)
        print(f"pushed {repo}")


if __name__ == "__main__":
    main()
