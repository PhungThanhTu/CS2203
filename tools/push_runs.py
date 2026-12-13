"""Publish every training run (checkpoints, logs, metrics) to the Hub.

The curated per-budget model repositories (``rafdb-fer-adacm-<M>`` and the
blur / supervised variants) ship one checkpoint each so that ``model.load`` is
a one-liner. This script publishes the *complete* set instead:

    phungthanhtu/rafdb-fer-checkpoints

mirroring ``outputs/`` as it is on disk, so every budget, every seed, every arm,
and the logs and metrics behind the tables can be downloaded.

``best.pt`` files are deliberately skipped: they were selected on the test
split and are not the checkpoints the report evaluates.

Usage:
    python tools/push_runs.py --local     # list what would be uploaded
    python tools/push_runs.py             # create + upload
"""

import argparse
import os
import time

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(ROOT, "outputs")
USER = "phungthanhtu"
REPO = f"{USER}/rafdb-fer-checkpoints"

README = """---
license: other
tags:
- facial-expression-recognition
- semi-supervised
- raf-db
---

# RAF-DB semi-supervised FER - every run of the study

This repository mirrors the `outputs/` directory of the project: **48 runs**
(4 label budgets x 3 seeds, plus the exploratory arms), the final EMA
checkpoint of each run, its metrics, its training log and its per-run plots.

The paper evaluates the test split **once**, after the last epoch, so `last.pt`
is the checkpoint behind every reported number. `best.pt` files are not
included: they were selected on the test split and are not used in the report.

## Layout

| directory | arm | runs |
|---|---|---|
| `refaug/` | Ada-CM with the released RandAugment (the paper's ladder) | 4 budgets x seeds 5, 6, 7 |
| `baseline/` | supervised-only control, same backbone and schedule | 4 budgets x seeds 5, 6, 7 |
| `aug/blur1/` | Ada-CM + Gaussian blur on the unlabelled strong view | 4 budgets x seeds 5, 6, 7 |
| `faithful/` | earlier Ada-CM run with the torchvision augmentation implementation | seeds 5, 6, 7 at 100 labels; seed 5 elsewhere |
| `aug/strong-ref/`, `aug/strong-hard/` | exploratory labelled-branch arms, dropped from the paper | 100 labels x seeds 5, 6, 7 |

Run directories are named `n<budget>_seed<seed>`, e.g.
`refaug/n4000_seed5`.

## Files in a run directory

| file | what |
|---|---|
| `last.pt` | EMA weights + config + class names (85 MB) |
| `eval_last.json` | test accuracy, macro-F1, per-class F1, calibration |
| `history.json` | per-epoch training and test curve |
| `train.log`, `eval.log`, `run.log` | training / evaluation logs |
| `curves.png`, `cm_last.png` | learning curves and confusion matrix |

## Loading a checkpoint

```python
import torch

ckpt = torch.load("refaug/n4000_seed5/last.pt", map_location="cpu",
                  weights_only=False)
state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
```

The network is the ResNet-18 of `model.py` in the curated repositories; the
config in the checkpoint has the input size, mean, std and dropout.

## Backbone

`backbone/resnet18_msceleb.pth` is the ResNet-18 pretrained on MS-Celeb-1M that
every run starts from (181 MB). Put it at `models/resnet18_msceleb.pth` in the
project and `PIPELINE/train.py` picks it up:

```python
from huggingface_hub import hf_hub_download
hf_hub_download("phungthanhtu/rafdb-fer-checkpoints",
                "backbone/resnet18_msceleb.pth",
                local_dir="models", local_dir_use_symlinks=False)
```

## Curated one-checkpoint repositories

For everyday use, one seed is published as a small self-contained model repo
with `model.py` and `example.py`:

`{user}/rafdb-fer-adacm-{{100,400,2000,4000}}`,
`{user}/rafdb-fer-adacm-blur-{{100,400,2000,4000}}`,
`{user}/rafdb-fer-supervised-{{100,400,2000,4000}}`.

## Datasets

The exact splits are private (`{user}/rafdb-fer-ssl-{{100,400,2000,4000}}`)
because RAF-DB is licensed for research use only and cannot be redistributed.

## Licence

Research use only. Derived from RAF-DB (Li et al., 2017); the RAF-DB licence
applies.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token-file", default=os.path.join(ROOT, ".HFTOKEN"))
    args = ap.parse_args()

    files = []
    for dirpath, _, names in os.walk(OUTPUTS):
        for name in names:
            if name.endswith("best.pt"):
                continue
            path = os.path.join(dirpath, name)
            files.append((os.path.relpath(path, OUTPUTS),
                          os.path.getsize(path)))
    total = sum(size for _, size in files) / 1e9
    print(f"{len(files)} files, {total:.2f} GB")

    if args.local:
        for rel, size in files[:10]:
            print(f"  {rel:<48} {size / 1e6:8.1f} MB")
        print("  ...")
        return

    token = None
    if os.path.exists(args.token_file):
        with open(args.token_file, encoding="utf-8") as f:
            token = f.read().strip()
    api = HfApi(token=token)

    for attempt in range(8):
        try:
            api.create_repo(REPO, private=args.private, exist_ok=True)
            break
        except Exception as exc:
            print(f"create {attempt + 1}: {type(exc).__name__} {str(exc)[:80]}")
            time.sleep(4 * (attempt + 1))
    else:
        raise RuntimeError(f"cannot create {REPO}")

    api.upload_file(path_or_fileobj=README.encode("utf-8"),
                    path_in_repo="README.md", repo_id=REPO,
                    commit_message="Add the run index")
    print("README pushed")

    for attempt in range(6):
        try:
            api.upload_folder(folder_path=OUTPUTS, repo_id=REPO,
                              ignore_patterns=["*best.pt", "__pycache__/*",
                                               "*.pyc"],
                              commit_message="All runs: checkpoints, metrics, logs")
            break
        except Exception as exc:
            print(f"upload {attempt + 1}: {type(exc).__name__} {str(exc)[:120]}")
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError("upload failed")

    print(f"pushed https://huggingface.co/{REPO}")


if __name__ == "__main__":
    main()
