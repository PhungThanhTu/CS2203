import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import io
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import Dataset
from torchvision import transforms as T

# All paths are anchored at the repository root, so the scripts work from any
# working directory (python PIPELINE/train.py from the root, or from elsewhere).
ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = str(ROOT / "data" / "rafdb" / "DATASET")
MS_CELEB_CKPT = str(ROOT / "models" / "resnet18_msceleb.pth")
EMOTIONS = {0: "Surprise", 1: "Fear", 2: "Disgust", 3: "Happiness", 4: "Sadness", 5: "Anger", 6: "Neutral"}
NUM_CLASSES = 7
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def list_split(split):
    root = os.path.join(DATASET_DIR, split)
    items = []
    for label_dir in sorted(os.listdir(root), key=lambda d: int(d)):
        class_dir = os.path.join(root, label_dir)
        for fname in os.listdir(class_dir):
            items.append((os.path.join(class_dir, fname), int(label_dir) - 1))
    return items


class RAFDataset(Dataset):
    """RAF-DB image list with selectable view modes.

    ``single``  -> (weak, label)                  labelled, reference protocol
    ``triple``  -> (weak, weak, strong), label    unlabelled, reference protocol
    ``pair``    -> (weak, strong), label          labelled, augmentation arm
    ``strong``  -> (strong, label)                labelled, augmentation arm
    """

    def __init__(self, items, transform, strong_transform=None, mode=None):
        self.items = items
        self.transform = transform
        self.strong_transform = strong_transform
        self.mode = mode or ("triple" if strong_transform is not None else "single")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        img = Image.open(path).convert("RGB")
        if self.mode == "strong":
            return self.strong_transform(img), label
        if self.mode == "pair":
            return (self.transform(img), self.strong_transform(img)), label
        if self.mode == "triple":
            return (self.transform(img), self.transform(img), self.strong_transform(img)), label
        return self.transform(img), label


class HFRafDataset(Dataset):
    """Wrapper around a split object; images are decoded lazily per item."""

    def __init__(self, hf_split, transform, strong_transform=None, mode=None):
        self.hf = hf_split
        self.transform = transform
        self.strong_transform = strong_transform
        self.mode = mode or ("triple" if strong_transform is not None else "single")

    def __len__(self):
        return len(self.hf)

    def __getitem__(self, index):
        rec = self.hf[index]
        img = rec["image"].convert("RGB")
        label = int(rec["label"])
        if self.mode == "strong":
            return self.strong_transform(img), label
        if self.mode == "pair":
            return (self.transform(img), self.strong_transform(img)), label
        if self.mode == "triple":
            return (self.transform(img), self.transform(img), self.strong_transform(img)), label
        return self.transform(img), label


class ParquetSplit:
    """Split stored as a parquet file with ``image`` (JPEG bytes), ``label``, ``path``."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=["image", "label"])
        self._images = table.column("image").to_pylist()
        self.labels = table.column("label").to_pylist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        img = Image.open(io.BytesIO(self._images[index])).convert("RGB")
        return {"image": img, "label": int(self.labels[index])}


def load_hf_splits(source):
    """Load (labeled, unlabeled, test) from a Hub repo id or a local folder."""
    if os.path.isdir(source):
        root = source
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo_id=source, repo_type="dataset")
    return tuple(ParquetSplit(os.path.join(root, f"{name}.parquet"))
                 for name in ("labeled", "unlabeled", "test"))


def make_weak_transform():
    return T.Compose([
        T.Resize(224),
        T.RandomApply([T.RandomCrop(224, padding=8)], p=0.5),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


# ---------------------------------------------------------------------------
# The authors' RandAugment (dataset/randaugment.py in the released code).
# Two details matter: the magnitude argument is ignored (every operation samples
# its strength uniformly over its full range) and a Cutout is applied always.
# ---------------------------------------------------------------------------
def _autocontrast(img, _):
    return ImageOps.autocontrast(img)


def _brightness(img, v):
    return ImageEnhance.Brightness(img).enhance(v)


def _color(img, v):
    return ImageEnhance.Color(img).enhance(v)


def _contrast(img, v):
    return ImageEnhance.Contrast(img).enhance(v)


def _equalize(img, _):
    return ImageOps.equalize(img)


def _identity(img, _):
    return img


def _posterize(img, v):
    return ImageOps.posterize(img, int(max(1, v)))


def _rotate(img, v):
    return img.rotate(v)


def _sharpness(img, v):
    return ImageEnhance.Sharpness(img).enhance(v)


def _shear_x(img, v):
    return img.transform(img.size, Image.AFFINE, (1, v, 0, 0, 1, 0))


def _shear_y(img, v):
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, v, 1, 0))


def _translate_x(img, v):
    return img.transform(img.size, Image.AFFINE, (1, 0, v * img.size[0], 0, 1, 0))


def _translate_y(img, v):
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, v * img.size[1]))


def _solarize(img, v):
    return ImageOps.solarize(img, int(v))


def _cutout(img, v):
    if v <= 0:
        return img
    v = v * img.size[0]
    w, h = img.size
    x0 = int(max(0, np.random.uniform(w) - v / 2.0))
    y0 = int(max(0, np.random.uniform(h) - v / 2.0))
    x1, y1 = min(w, x0 + v), min(h, y0 + v)
    img = img.copy()
    ImageDraw.Draw(img).rectangle((x0, y0, x1, y1), fill=(125, 123, 114))
    return img


class ReferenceRandAugment:
    """Faithful port of the authors' RandAugment: ``m`` is accepted and ignored."""

    OPS = [(_autocontrast, 0, 1), (_brightness, 0.05, 0.95), (_color, 0.05, 0.95),
           (_contrast, 0.05, 0.95), (_equalize, 0, 1), (_identity, 0, 1),
           (_posterize, 4, 8), (_rotate, -30, 30), (_sharpness, 0.05, 0.95),
           (_shear_x, -0.3, 0.3), (_shear_y, -0.3, 0.3), (_solarize, 0, 256),
           (_translate_x, -0.3, 0.3), (_translate_y, -0.3, 0.3)]

    def __init__(self, n=3, m=5):
        self.n, self.m = n, m

    def __call__(self, img):
        for op, lo, hi in random.choices(self.OPS, k=self.n):
            img = op(img, lo + (hi - lo) * random.random())
        return _cutout(img, random.random() * 0.5)


def make_strong_transform(num_ops=3, magnitude=5, blur_sigma=0.0, impl="reference"):
    """Strong view: RandAugment prepended to the weak pipeline, plus optional blur.

    ``impl`` selects the authors' RandAugment (``reference``) or torchvision's
    parameterised one (``tv``, used by the earlier runs). ``blur_sigma`` adds a
    Gaussian blur after the resize, so it is expressed in 224-pixel units.
    """
    first = (ReferenceRandAugment(num_ops, magnitude) if impl == "reference"
             else T.RandAugment(num_ops=num_ops, magnitude=magnitude))
    ops = [first, T.Resize(224)]
    if blur_sigma > 0:
        ops.append(T.RandomApply(
            [T.GaussianBlur(kernel_size=5, sigma=(0.1, blur_sigma))], p=0.5))
    ops += [T.RandomApply([T.RandomCrop(224, padding=8)], p=0.5),
            T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


def make_test_transform():
    return T.Compose([T.Resize(224), T.ToTensor(), T.Normalize(MEAN, STD)])


def per_class_quota(n_labeled):
    """Label budget of the paper: Fear gets n/10 (capped at 250), others split the rest."""
    fear = min(n_labeled // 10, 250)
    others = (n_labeled - fear) // (NUM_CLASSES - 1)
    quota = [others] * NUM_CLASSES
    quota[1] = fear
    quota[2] += n_labeled - sum(quota)
    return quota


def split_labeled(items, n_labeled, seed=5):
    """Return (labelled, unlabelled) item lists with the paper's per-class budget."""
    rng = np.random.RandomState(seed)
    labels = np.array([lab for _, lab in items])
    quota = per_class_quota(n_labeled)
    chosen = []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        take = min(quota[c], len(idx))
        chosen.extend(idx[:take].tolist())
    if n_labeled > len(chosen):
        rest = np.setdiff1d(np.arange(len(items)), chosen)
        rng.shuffle(rest)
        chosen.extend(rest[: n_labeled - len(chosen)].tolist())
    mask = np.zeros(len(items), dtype=bool)
    mask[chosen] = True
    labelled = [items[i] for i in np.where(mask)[0]]
    unlabelled = [items[i] for i in np.where(~mask)[0]]
    return labelled, unlabelled


# ---------------------------------------------------------------------------
# Model: ResNet-18 pretrained on MS-Celeb-1M (as in the Ada-CM reference)
# ---------------------------------------------------------------------------
class ResNet18MS(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained_path=None):
        super().__init__()
        base = tvm.resnet18(weights=None)
        if pretrained_path:
            ckpt = torch.load(pretrained_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)
            base.load_state_dict(state, strict=True)
        self.base = nn.Sequential(*list(base.children())[:-2])
        self.output = nn.Sequential(nn.Dropout(0.5), nn.Flatten())
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        feat = self.base(x)
        feat = F.avg_pool2d(feat, feat.size()[2:])
        feat = F.normalize(self.output(feat), dim=1)
        return self.classifier(feat), feat


def create_model(pretrained=True):
    return ResNet18MS(pretrained_path=MS_CELEB_CKPT if pretrained else None)


def save_model(model, path, meta=None, ema_model=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"arch": "resnet18_msceleb", "state_dict": model.state_dict(), "meta": meta or {}}
    if ema_model is not None:
        payload["ema_state_dict"] = ema_model.state_dict()
    torch.save(payload, path)
    print(f"Model saved to {path}")


def load_model(path, device="cpu", use_ema=True):
    """Load an Ada-CM checkpoint; by default the EMA weights, as the reference evaluates them."""
    ckpt = torch.load(path, map_location=device)
    model = create_model(pretrained=False)
    state = ckpt.get("state_dict", ckpt)
    if use_ema and "ema_state_dict" in ckpt:
        state = ckpt["ema_state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits, _ = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


# ---------------------------------------------------------------------------
# Losses and EMA
# ---------------------------------------------------------------------------
class SupConLoss(nn.Module):
    """SupCon / SimCLR loss, verbatim from the reference implementation (tau = 0.07).

    ``features`` has shape [B, n_views, D]. With no labels it reduces to the
    SimCLR objective over the two views of each unlabelled image.
    """

    def __init__(self, temperature=0.07, contrast_mode="all", base_temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        device = features.device
        if features.dim() > 3:
            features = features.view(features.shape[0], features.shape[1], -1)
        batch_size = features.shape[0]
        if labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        else:
            anchor_feature = contrast_feature
            anchor_count = contrast_count

        logits = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask), 1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1).clamp(min=1e-12)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


class WeightEMA:
    """Exponential moving average of the student, as in the reference code."""

    def __init__(self, model, ema_model, alpha=0.999, lr=5e-4):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.wd = 0.02 * lr
        for p, pe in zip(model.state_dict().values(), ema_model.state_dict().values()):
            pe.data.copy_(p.data.detach())

    @torch.no_grad()
    def step(self):
        one_minus = 1.0 - self.alpha
        for p, pe in zip(self.model.state_dict().values(), self.ema_model.state_dict().values()):
            if pe.dtype == torch.float32:
                pe.mul_(self.alpha).add_(p.detach() * one_minus)
                p.mul_(1 - self.wd)


def mask_generate(max_probs, max_idx, threshold):
    """Keep an unlabelled sample when its confidence clears its predicted class's margin."""
    thresh = torch.as_tensor(threshold, device=max_probs.device, dtype=max_probs.dtype)
    return (max_probs >= thresh[max_idx]).float()


@torch.no_grad()
def adaptive_threshold(outputs, targets, threshold, epoch):
    """T_c = max(0.97 * mean_conf_correct / (1 + e^-epoch), 0.8) on the labelled set."""
    probs = torch.softmax(outputs, dim=1)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(targets)
    new = list(threshold)
    for c in range(NUM_CLASSES):
        sel = correct & (targets == c)
        if sel.any():
            value = conf[sel].mean().item() * 0.97 / (1 + np.exp(-epoch))
            new[c] = max(value, 0.8)
        else:
            new[c] = 0.8
    return new


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return correct / total


@torch.no_grad()
def collect_outputs(model, loader, device):
    model.eval()
    outs, tgts = [], []
    for x, y in loader:
        x = x.to(device)
        logits, _ = model(x)
        outs.append(logits.float())
        tgts.append(y.to(device))
    return torch.cat(outs), torch.cat(tgts)
