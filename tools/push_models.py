"""Publish the trained Ada-CM checkpoints to the Hugging Face Hub.

Each label budget becomes a self-contained model repository:

    phungthanhtu/rafdb-fer-adacm-<M>

with four files:

    model.pt    EMA weights + config + class names + test metrics
    model.py    standalone network and load()/predict() helpers
    example.py  command line demo, no project code required
    README.md   model card

Usage:
    python tools/push_models.py            # seed 5, upload
    python tools/push_models.py --local    # build, do not upload

The curated repositories ship seed 5 (the checkpoint behind the report). Every
seed of the study is in ``phungthanhtu/rafdb-fer-checkpoints``; see
``tools/push_runs.py``.
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [100, 400, 2000, 4000]
USER = "phungthanhtu"

FAMILIES = {
    "adacm": {
        "runs": str(ROOT / "outputs" / "refaug"),
        "prefix": "rafdb-fer-adacm",
        "title": "Ada-CM on RAF-DB, {budget} labelled images",
        "blurb": ("Final EMA weights of the adaptive confidence margin method "
                  "(Ada-CM) trained on RAF-DB with only **{budget}** labelled "
                  "images."),
        "tags": "- semi-supervised",
    },
    "supervised": {
        "runs": str(ROOT / "outputs" / "baseline"),
        "prefix": "rafdb-fer-supervised",
        "title": "Supervised ResNet-18 on RAF-DB, {budget} labelled images",
        "blurb": ("The supervised-only control: the same backbone and schedule "
                  "trained with cross-entropy on **{budget}** labelled images "
                  "and no unlabelled data."),
        "tags": "- supervised",
    },
    "blur": {
        "runs": str(ROOT / "outputs" / "aug" / "blur1"),
        "prefix": "rafdb-fer-adacm-blur",
        "title": "Ada-CM + blur on RAF-DB, {budget} labelled images",
        "blurb": ("Final EMA weights of Ada-CM with a Gaussian blur "
                  "(sigma 0.1-1.0, p 0.5) added to the strong view of the "
                  "unlabelled images, trained on **{budget}** labelled images."),
        "tags": "- semi-supervised",
    },
}
CLASSES = ["Surprise", "Fear", "Disgust", "Happiness",
           "Sadness", "Anger", "Neutral"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

MODEL_PY = '''"""Standalone network for the Ada-CM checkpoints (no training code)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class AdaCM(nn.Module):
    def __init__(self, num_classes=7, dropout=0.5):
        super().__init__()
        base = resnet18(weights=None)
        self.base = nn.Sequential(*list(base.children())[:-2])
        self.output = nn.Sequential(nn.Dropout(dropout), nn.Flatten())
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        feat = self.base(x)
        feat = F.avg_pool2d(feat, feat.size()[2:])
        feat = F.normalize(self.output(feat), dim=1)
        return self.classifier(feat), feat


def load(repo_id, filename="model.pt", device="cpu"):
    """Download a checkpoint and return a ready-to-use network."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, filename)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = AdaCM(len(ckpt["classes"]), ckpt["config"]["dropout"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval().to(device)
    net.classes = ckpt["classes"]
    net.config = ckpt["config"]
    net.metrics = ckpt.get("meta", {})
    return net


def predict(net, image_path, device="cpu", topk=3):
    """Return [(class name, probability), ...] for one image."""
    from PIL import Image
    from torchvision import transforms

    cfg = net.config
    prep = transforms.Compose([
        transforms.Resize(cfg["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        logits, _ = net(prep(img).unsqueeze(0).to(device))
        probs = logits.softmax(dim=1)[0]
    top = torch.topk(probs, min(topk, len(net.classes)))
    return [(net.classes[i], float(v)) for v, i in zip(top.values, top.indices)]
'''

EXAMPLE_PY = '''"""Predict the expression of one or more images with a published model.

    python example.py ../../face.jpg
    python example.py a.jpg b.jpg --repo {user}/rafdb-fer-adacm-4000
"""

import argparse

import model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--repo", default="{default_repo}")
    args = ap.parse_args()

    net = model.load(args.repo)
    print(f"{{args.repo}}")
    for path in args.images:
        print(path)
        for name, prob in model.predict(net, path):
            print(f"  {{name:<10s}} {{prob:.3f}}")


if __name__ == "__main__":
    main()
'''

README = """---
license: other
tags:
- facial-expression-recognition
- semi-supervised
- raf-db
library_name: pytorch
---

# {title}

{blurb} This is the checkpoint behind the `{budget}` row of the report.

| field | value |
|---|---|
| backbone | ResNet-18, MS-Celeb-1M pretrained, 224x224 |
| trained on | {budget} labelled + {unlabeled} unlabelled RAF-DB training images |
| seed | {seed} |
| test accuracy | **{acc}%** |
| macro-F1 | {f1}% |
| ECE (10 bins) | {ece} |

The other budgets are published as
`{user}/{prefix}-{{100,400,2000,4000}}`. This repository ships seed
{seed}; every seed of the study is in
`{user}/rafdb-fer-checkpoints`.

## Files

| file | what |
|---|---|
| `model.pt` | weights + config + class names + metrics (no pickled classes) |
| `model.py` | standalone network, `load()`, `predict()` |
| `example.py` | command line demo |

## Quickstart

```bash
pip install torch torchvision pillow huggingface_hub
python example.py face.jpg
```

```python
from huggingface_hub import hf_hub_download
import torch, model

net = model.load("{user}/rafdb-fer-adacm-{budget}")
print(model.predict(net, "face.jpg"))
```

`model.load` downloads the weights, rebuilds the network and returns it in eval
mode; nothing from the training pipeline is needed.

## Classes

`{classes}`

## Preprocessing

Resize the shorter side to 224, `ToTensor`, then normalise with
`mean={mean}` and `std={std}`. Training used random resized crops and RandAugment;
inference uses neither.

## Intended use and limits

Research use on aligned face images, the same kind as RAF-DB. The model was
trained on {budget} labelled faces, so it is weakest on fear, sadness and neutral,
which are the classes most often confused in the report. RAF-DB is licensed for
non-commercial research; do not use this checkpoint on people in production.
"""


def export(budget, seed, out_dir, runs):
    run = os.path.join(runs, f"n{budget}_seed{seed}")
    ckpt = torch.load(os.path.join(run, "last.pt"), map_location="cpu",
                      weights_only=False)
    state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    with open(os.path.join(run, "eval_last.json"), encoding="utf-8") as f:
        ev = json.load(f)

    payload = {
        "arch": ckpt.get("arch", "resnet18_msceleb"),
        "state_dict": state,
        "classes": CLASSES,
        "config": {
            "image_size": 224,
            "mean": MEAN,
            "std": STD,
            "dropout": 0.5,
            "num_classes": len(CLASSES),
        },
        "meta": {
            "budget": budget,
            "seed": seed,
            "epochs": ckpt.get("meta", {}).get("epoch"),
            "test_accuracy": round(ev["accuracy"] * 100, 2),
            "macro_f1": round(ev["macro_f1"] * 100, 2),
            "ece_10bin": round(ev["calibration"]["ece_10bin"], 3),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    torch.save(payload, os.path.join(out_dir, "model.pt"))
    return payload


def write_card(out_dir, budget, seed, meta, family):
    spec = FAMILIES[family]
    unlabeled = {100: "12,171", 400: "11,871", 2000: "10,271",
                 4000: "8,271"}[budget]
    text = README.format(
        user=USER, budget=budget, seed=seed, unlabeled=unlabeled,
        title=spec["title"].format(budget=budget),
        blurb=spec["blurb"].format(budget=budget),
        prefix=spec["prefix"],
        acc=f"{meta['test_accuracy']:.2f}", f1=f"{meta['macro_f1']:.2f}",
        ece=f"{meta['ece_10bin']:.3f}",
        classes="`, `".join(CLASSES), mean=MEAN, std=STD,
    )
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--family", default="adacm",
                    choices=sorted(FAMILIES))
    ap.add_argument("--local", action="store_true", help="build, do not upload")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--token-file", default=str(ROOT / ".HFTOKEN"))
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(),
                                                  "adacm_models"))
    args = ap.parse_args()
    seeds = [args.seed]
    spec = FAMILIES[args.family]

    api = None
    if not args.local:
        from huggingface_hub import HfApi
        token = None
        if os.path.exists(args.token_file):
            with open(args.token_file, encoding="utf-8") as f:
                token = f.read().strip()
        api = HfApi(token=token) if token else HfApi()

    for budget in BUDGETS:
        for seed in seeds:
            repo = f"{USER}/{spec['prefix']}-{budget}"
            out_dir = os.path.join(args.out, f"{args.family}_{budget}_seed{seed}")
            payload = export(budget, seed, out_dir, spec["runs"])
            write_card(out_dir, budget, seed, payload["meta"], args.family)
            with open(os.path.join(out_dir, "model.py"), "w", encoding="utf-8") as f:
                f.write(MODEL_PY)
            with open(os.path.join(out_dir, "example.py"), "w", encoding="utf-8") as f:
                f.write(EXAMPLE_PY.format(user=USER, default_repo=repo))
            size = os.path.getsize(os.path.join(out_dir, "model.pt")) / 1e6
            print(f"{repo} seed{seed}: acc {payload['meta']['test_accuracy']} "
                  f"({size:.0f} MB)")

            if api is None:
                continue
            for attempt in range(8):
                try:
                    api.create_repo(repo, private=args.private, exist_ok=True)
                    break
                except Exception as e:  # create can also be reset
                    print(f"  create {attempt + 1}: {type(e).__name__} "
                          f"{str(e)[:80]}")
                    time.sleep(4 * (attempt + 1))
            else:
                raise RuntimeError(f"cannot create {repo}")

            for attempt in range(8):
                try:
                    api.upload_folder(folder_path=out_dir, repo_id=repo,
                                      ignore_patterns=["__pycache__/*", "*.pyc"],
                                      commit_message=f"seed {seed}")
                    break
                except Exception as e:  # network resets are common here
                    print(f"  attempt {attempt + 1}: {type(e).__name__} "
                          f"{str(e)[:100]}")
                    time.sleep(4 * (attempt + 1))
            else:
                raise RuntimeError(f"upload failed for {repo}")
            print(f"  pushed https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
