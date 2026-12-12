"""The models behind the site: published checkpoints and the frozen backbone.

Three families are exposed:

``adacm``       Ada-CM, semi-supervised, one per label budget (Hugging Face)
``supervised``  the supervised-only control, same backbone and budget
``frozen``      the MS-Celeb-1M backbone before any RAF-DB training, with a
                nearest-class-mean head fitted on the labelled split

The first two are downloaded from ``phungthanhtu`` repositories; nothing is
re-trained here.
"""

import json
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from .config import (BUDGETS, CACHE_DIR, CLASSES, EPOCHS, EVAL_DIR, HF_USER,
                     REPO, TOKEN)
from . import dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MSCELEB = REPO / "models" / "resnet18_msceleb.pth"
FROZEN_T = 0.02          # cosine scale for the class-mean head
FROZEN_BUDGET = 4000     # class means come from the largest labelled split

SPECS = []
for _b in BUDGETS:
    SPECS.append({
        "id": f"adacm-{_b}",
        "family": "adacm",
        "budget": _b,
        "blur": 0.0,
        "repo": f"{HF_USER}/rafdb-fer-adacm-{_b}",
        "name": f"{HF_USER}/rafdb-fer-adacm-{_b}",
    })
for _b in BUDGETS:
    SPECS.append({
        "id": f"adacm-blur-{_b}",
        "family": "blur",
        "budget": _b,
        "blur": 1.0,
        "repo": f"{HF_USER}/rafdb-fer-adacm-blur-{_b}",
        "name": f"{HF_USER}/rafdb-fer-adacm-blur-{_b}",
    })
for _b in BUDGETS:
    SPECS.append({
        "id": f"supervised-{_b}",
        "family": "supervised",
        "budget": _b,
        "blur": 0.0,
        "repo": f"{HF_USER}/rafdb-fer-supervised-{_b}",
        "name": f"{HF_USER}/rafdb-fer-supervised-{_b}",
    })
SPECS.append({
    "id": "msceleb",
    "family": "frozen",
    "budget": None,
    "blur": 0.0,
    "repo": None,
    "name": "resnet18-msceleb (frozen)",
})
BY_ID = {s["id"]: s for s in SPECS}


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


def spec(model_id: str):
    if model_id not in BY_ID:
        raise KeyError(f"unknown model {model_id}")
    return BY_ID[model_id]


def _download(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename, token=TOKEN)


@lru_cache(maxsize=8)
def _checkpoint(model_id: str):
    s = spec(model_id)
    path = _download(s["repo"], "model.pt")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = AdaCM(len(ckpt["classes"]), ckpt["config"]["dropout"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval().to(DEVICE)
    for p in net.parameters():
        p.requires_grad_(False)
    return {"net": net, "ckpt": ckpt}


@lru_cache(maxsize=1)
def _backbone():
    net = AdaCM()
    ckpt = torch.load(MSCELEB, map_location="cpu")
    base = resnet18(weights=None)
    base.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
    net.base = nn.Sequential(*list(base.children())[:-2])
    net.eval().to(DEVICE)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@lru_cache(maxsize=1)
def _class_means():
    cache = CACHE_DIR / f"means_{FROZEN_BUDGET}.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu")
    net = _backbone()
    t = dataset.table(FROZEN_BUDGET, "labeled")
    images = t.column("image").to_pylist()
    labels = t.column("label").to_pylist()
    feats = _features(net, images)
    means = torch.stack([
        F.normalize(feats[[i for i, y in enumerate(labels) if int(y) == c]].mean(0),
                    dim=0) for c in range(len(CLASSES))
    ])
    torch.save(means, cache)
    return means


def _features(net, images):
    from .imaging import tensor_from_bytes

    out = []
    for i in range(0, len(images), 64):
        batch = torch.stack([tensor_from_bytes(b) for b in images[i:i + 64]])
        with torch.no_grad():
            _, feat = net(batch.to(DEVICE))
        out.append(feat.cpu())
    return torch.cat(out)


def _frozen_probs(tensors):
    net = _backbone()
    x = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        _, feat = net(x)
    sim = feat.cpu() @ _class_means().T
    return (sim / FROZEN_T).softmax(dim=1).tolist(), sim.cpu().tolist()


def probs_for(model_id: str, tensors):
    """Softmax rows for a batch of tensors."""
    if not tensors:
        return []
    if spec(model_id)["family"] == "frozen":
        return _frozen_probs(tensors)[0]
    net = _checkpoint(model_id)["net"]
    x = torch.stack(tensors).to(DEVICE)
    with torch.no_grad():
        logits, _ = net(x)
        return logits.softmax(dim=1).cpu().tolist()


def similarity_for(tensors):
    """Cosine similarities of the frozen head (for the explain view)."""
    return _frozen_probs(tensors)[1]


def meta(model_id: str):
    s = spec(model_id)
    if s["family"] == "frozen":
        return {"classes": CLASSES, "repo": s["name"], "device": DEVICE,
                "budget": None, "seed": None, "epochs": None,
                "frozen": True, "temperature": FROZEN_T,
                "means_from": FROZEN_BUDGET}
    ck = _checkpoint(model_id)["ckpt"]
    out = dict(ck.get("meta") or {})
    out["classes"] = ck["classes"]
    out["repo"] = s["repo"]
    out["device"] = DEVICE
    out["family"] = s["family"]
    return out


def eval_metrics(model_id: str):
    s = spec(model_id)
    if s["family"] == "frozen":
        cache = CACHE_DIR / "frozen_metrics.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        return {}
    if s["family"] == "adacm":
        path = REPO / "outputs" / "refaug" / f"n{s['budget']}_seed5"
    elif s["family"] == "blur":
        path = REPO / "outputs" / "aug" / "blur1" / f"n{s['budget']}_seed5"
    else:
        path = REPO / "outputs" / "baseline" / f"n{s['budget']}_seed5"
    path = path / "eval_last.json"
    if not path.exists():
        return {}
    ev = json.loads(path.read_text(encoding="utf-8"))
    return {
        "accuracy": round(ev["accuracy"] * 100, 2),
        "macro_f1": round(ev["macro_f1"] * 100, 2),
        "ece_10bin": round(ev["calibration"]["ece_10bin"], 3),
        "mean_conf_correct": round(ev["calibration"]["mean_conf_correct"], 3),
        "mean_conf_wrong": round(ev["calibration"]["mean_conf_wrong"], 3),
    }


def _accumulate(net, batch, labels, sums, counts):
    x = torch.stack(batch).to(DEVICE)
    with torch.no_grad():
        logits, _ = net(x)
    probs = logits.softmax(dim=1).cpu()
    for row, y in zip(probs, labels):
        if int(row.argmax()) == y:
            sums[y] += float(row[y])
            counts[y] += 1


@lru_cache(maxsize=8)
def margins(model_id: str):
    """Per-class acceptance margins of the final teacher of one checkpoint.

    The training loop stores no margin table, so it is rebuilt from the final
    teacher on the labelled split, with the deterministic view used at test
    time. The formula is the one in the report, at the last epoch.
    """
    s = spec(model_id)
    if s["family"] not in ("adacm", "blur"):
        raise ValueError(f"{model_id} has no acceptance margin")
    cache = CACHE_DIR / f"margins_{model_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    net = _checkpoint(model_id)["net"]
    t = dataset.table(s["budget"], "labeled")
    images = t.column("image").to_pylist()
    labels = t.column("label").to_pylist()
    sums = [0.0] * len(CLASSES)
    counts = [0] * len(CLASSES)

    from .imaging import tensor_from_bytes

    batch, batch_labels = [], []
    for raw, y in zip(images, labels):
        batch.append(tensor_from_bytes(raw))
        batch_labels.append(int(y))
        if len(batch) == 64:
            _accumulate(net, batch, batch_labels, sums, counts)
            batch, batch_labels = [], []
    if batch:
        _accumulate(net, batch, batch_labels, sums, counts)

    divisor = 1.0 + float(torch.exp(torch.tensor(-float(EPOCHS))))
    table = {}
    for c, name in enumerate(CLASSES):
        conf = sums[c] / counts[c] if counts[c] else 1.0
        table[name] = {
            "confidence": round(conf, 4),
            "samples": counts[c],
            "threshold": round(max(0.97 * conf / divisor, 0.8), 4),
        }
    cache.write_text(json.dumps(table, indent=2), encoding="utf-8")
    return table


def summary():
    rows = []
    for s in SPECS:
        ev = eval_metrics(s["id"])
        row = {
            "id": s["id"],
            "name": s["name"],
            "family": s["family"],
            "budget": s["budget"],
            "repo": s["repo"],
            "test_accuracy": ev.get("accuracy"),
            "macro_f1": ev.get("macro_f1"),
            "ece": ev.get("ece_10bin"),
        }
        rows.append(row)
    return rows
