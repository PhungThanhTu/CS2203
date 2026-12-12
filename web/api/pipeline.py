"""The explain views: what each model does to one image, with real numbers.

Every number here comes from the selected model. The Ada-CM view follows the
training loop of the report; the supervised view shows the cross-entropy branch
only; the frozen view shows the MS-Celeb features and the class-mean head.
"""

import math
import random

import torch

from . import dataset, faces, imaging, models
from .config import CLASSES


# --------------------------------------------------------------------------
# small helpers

def F(k, v, ktex=None, vtex=None):
    """One fact row; ``*tex`` fields are LaTeX rendered by the front end."""
    return {"k": k, "v": v, "ktex": ktex, "vtex": vtex}


def _step(step_id, title, body, **extra):
    return {"id": step_id, "title": title, "body": body, **extra}


def _table(probs, k=3):
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    if k is not None:
        order = order[:k]
    return [{"label": CLASSES[i], "p": round(float(probs[i]), 4)} for i in order]


def _argmax(probs):
    return max(range(len(probs)), key=lambda i: probs[i])


def _flat_pos(budget, split, idx):
    for pos, r in enumerate(dataset.train_index(budget)):
        if r["split"] == split and r["idx"] == idx:
            return pos
    raise KeyError((budget, split, idx))


def _model_block(model_id):
    s = models.spec(model_id)
    return {"id": model_id, "name": s["name"], "family": s["family"],
            "budget": s["budget"], "repo": s["repo"]}


# --------------------------------------------------------------------------
# train page

def explain_train(budget: int, split: str, idx: int, model_id: str, seed=None):
    if split == "test":
        raise ValueError("test rows use explain_test")
    entry = dataset.train_index(budget)[_flat_pos(budget, split, idx)]
    label = dataset.label_name(entry["label"])
    img = imaging.to_pil(dataset.image_bytes(budget, split, idx))
    family = models.spec(model_id)["family"]

    if family == "frozen":
        return _train_frozen(model_id, img, entry, label)
    if family == "supervised":
        return _train_supervised(model_id, img, entry, label)
    return _train_adacm(model_id, img, entry, label, seed, idx)


def _sample_step(entry, label, img, extra_facts=(), body=None):
    if body is None:
        body = ("This image has a human label, so the labelled branch trains on "
                "it." if label else
                "This image has no human label. It sits in the unlabelled pool.")
    return _step(
        "sample",
        "1. The sample",
        body,
        image=imaging.data_url(img),
        facts=[
            F("file", entry["path"]),
            F("split", "labelled" if label else "unlabelled"),
            F("human label", label or "none"),
            *extra_facts,
        ],
    )


def _train_adacm(model_id, img, entry, label, seed, idx):
    spec = models.spec(model_id)
    budget = spec["budget"]
    net = models._checkpoint(model_id)["net"]
    table = models.margins(model_id)
    rng = random.Random(seed if seed is not None else budget * 100003 + idx)

    w1, win1 = imaging.weak_view(img, rng)
    w2, win2 = imaging.weak_view(img, rng)
    p1, p2 = models.probs_for(model_id, [imaging.tensor_from_pil(w1),
                                         imaging.tensor_from_pil(w2)])
    avg = [(a + b) / 2.0 for a, b in zip(p1, p2)]
    yhat = _argmax(avg)
    conf = avg[yhat]
    margin = table[CLASSES[yhat]]
    accepted = conf >= margin["threshold"]

    steps = [
        _sample_step(entry, label, img),
        _step(
            "weak",
            "2. Two weak views",
            "The image is resized to 224 px, padded by 8 px, then a 224 px "
            "window is cropped at random and flipped with probability 0.5. No "
            "colour change, no rotation.",
            views=[
                {"image": imaging.data_url(w1), "window": win1,
                 "probs": _table(p1, k=None), "argmax": CLASSES[_argmax(p1)]},
                {"image": imaging.data_url(w2), "window": win2,
                 "probs": _table(p2, k=None), "argmax": CLASSES[_argmax(p2)]},
            ],
        ),
        _step(
            "pseudo",
            "3. Pseudo-label",
            "The two softmax outputs are averaged. The most likely class "
            "becomes the pseudo-label and its probability becomes the "
            "confidence.",
            probs=_table(avg, k=7),
            facts=[F("pseudo-label", CLASSES[yhat], "\\hat{y}"),
                   F("confidence", f"{conf:.3f}", "c")],
        ),
        _step(
            "margin",
            "4. Per-class margin",
            "Ada-CM compares the confidence with a bar computed for that class "
            "from the labelled split. The bar tightens over the epochs and "
            "never drops below 0.8.",
            formula=(r"T_c=\max\left(\frac{0.97\,\bar{c}_c}"
                     r"{1+e^{-\epsilon}},\;0.8\right)"),
            facts=[
                F("class", CLASSES[yhat], "c"),
                F("threshold", f"{margin['threshold']:.4f}", "T_c"),
                F("confidence", f"{conf:.3f}", "c"),
                F("decision", "accept" if accepted else "reject",
                  None, r"c\geq T_{\hat y}" if accepted
                  else r"c<T_{\hat y}"),
            ],
            accepted=accepted,
        ),
    ]

    if accepted:
        strong, win3 = imaging.strong_view(img, rng,
                                           blur_sigma=spec.get("blur", 0.0))
        ps = models.probs_for(model_id, [imaging.tensor_from_pil(strong)])[0]
        loss_u = -math.log(max(ps[yhat], 1e-9))
        blur_note = (" This checkpoint adds the Gaussian blur of Section 4.3 "
                     "to the strong view." if spec.get("blur") else "")
        steps.append(_step(
            "accept",
            "5a. Accepted: strong view",
            "RandAugment draws three operations, the always-on Cutout paints a "
            "grey square, then the same crop and flip apply. The model is "
            "trained to reproduce the pseudo-label from this distorted copy."
            + blur_note,
            image=imaging.data_url(strong),
            probs=_table(ps, k=None),
            facts=[
                F("operations", ", ".join(win3.get("ops", []))),
                F("probability of the pseudo-label", f"{ps[yhat]:.3f}",
                  r"p(\hat{y}\mid x^{s})"),
                F("loss", f"{loss_u:.3f}",
                  r"\mathcal{L}_{u}=-\log p(\hat{y}\mid x^{s})"),
            ],
        ))
    else:
        x = torch.stack([imaging.tensor_from_pil(w1),
                         imaging.tensor_from_pil(w2)]).to(models.DEVICE)
        with torch.no_grad():
            _, feat = net(x)
        cos = float(torch.dot(feat[0], feat[1]))
        steps.append(_step(
            "reject",
            "5b. Rejected: contrastive term",
            "No pseudo-label is used. The two weak views are the same face, so "
            "their 512-d features are pulled together; the image still shapes "
            "the representation.",
            facts=[
                F("cosine between the two features", f"{cos:.3f}",
                  r"\cos(z_1,z_2)"),
                F("loss", "supervised contrastive on the pair",
                  r"\mathcal{L}_{con}"),
            ],
        ))

    if label:
        p_human = p1[CLASSES.index(label)]
        steps.insert(1, _step(
            "labelled",
            "1b. Labelled branch",
            "Because the sample has a human label, it also contributes the "
            "supervised term, computed on a single weak view.",
            facts=[
                F("human label", label, "y"),
                F("probability of the label", f"{p_human:.3f}", r"p(y)"),
                F("loss", f"{-math.log(max(p_human, 1e-9)):.3f}",
                  r"\mathcal{L}_{ce}=-\log p(y)"),
                F("model agrees", "yes" if CLASSES.index(label) ==
                  _argmax(p1) else "no"),
            ],
        ))

    steps.append(_step(
        "batch",
        "6. Into the batch",
        "Batches mix 16 labelled and 16 unlabelled images. The three terms "
        "enter with fixed weights.",
        formula=(r"\mathcal{L}=0.5\,\mathcal{L}_{ce}+\mathcal{L}_{u}"
                 r"+0.1\,\mathcal{L}_{con}"),
        facts=[
            F("L_ce", "labelled images only · weight 0.5",
              r"\mathcal{L}_{ce}"),
            F("L_u", "accepted pseudo-labels · weight 1.0",
              r"\mathcal{L}_{u}"),
            F("L_con", "rejected samples · weight 0.1",
              r"\mathcal{L}_{con}"),
        ],
    ))

    return {
        "kind": "train",
        "model": _model_block(model_id),
        "sample": {"split": entry["split"], "idx": entry["idx"],
                   "human_label": label},
        "prediction": {"label": CLASSES[yhat], "confidence": round(conf, 4),
                       "accepted": accepted,
                       "threshold": margin["threshold"]},
        "margins": table,
        "steps": steps,
    }


def _train_supervised(model_id, img, entry, label):
    budget = models.spec(model_id)["budget"]
    view, win = imaging.weak_view(img, random.Random(budget * 7919 + entry["idx"]))
    p = models.probs_for(model_id, [imaging.tensor_from_pil(view)])[0]
    top = _argmax(p)

    steps = [
        _sample_step(entry, label, img),
        _step(
            "weak",
            "2. Single weak view",
            "The supervised control sees one weak view: resize, pad, crop, "
            "flip. It never needs a second view because it never makes "
            "pseudo-labels.",
            views=[{"image": imaging.data_url(view), "window": win,
                    "probs": _table(p, k=None), "argmax": CLASSES[top]}],
        ),
    ]

    if label:
        p_human = p[CLASSES.index(label)]
        steps.append(_step(
            "ce",
            "3. Cross-entropy",
            "The only loss is the usual cross-entropy against the human label.",
            formula=r"\mathcal{L}=\mathrm{CE}\big(f_\theta(x),y\big)",
            facts=[
                F("human label", label, "y"),
                F("probability of the label", f"{p_human:.3f}", r"p(y)"),
                F("loss", f"{-math.log(max(p_human, 1e-9)):.3f}",
                  r"\mathcal{L}"),
                F("model agrees", "yes" if CLASSES.index(label) == top else "no"),
            ],
        ))
    else:
        steps.append(_step(
            "unused",
            "3. Not used for training",
            "This image has no label and this model ignores unlabelled data, so "
            "it never contributes a gradient. The prediction above is only "
            "shown as an illustration.",
        ))

    return {
        "kind": "train",
        "model": _model_block(model_id),
        "sample": {"split": entry["split"], "idx": entry["idx"],
                   "human_label": label},
        "prediction": {"label": CLASSES[top], "confidence": round(p[top], 4),
                       "accepted": None, "threshold": None},
        "margins": None,
        "steps": steps,
    }


def _train_frozen(model_id, img, entry, label):
    view = img.resize((224, 224))
    sims = models.similarity_for([imaging.tensor_from_pil(view)])[0]
    probs = models.probs_for(model_id, [imaging.tensor_from_pil(view)])[0]
    top = _argmax(probs)
    means = models._class_means()

    steps = [
        _sample_step(entry, label, img, extra_facts=[
            F("training", "none: this is the starting backbone")],
            body=("This image comes from the training pool. The backbone below "
                  "never trained on it: it only turns the face into a feature, "
                  "and the classifier is fitted on the labelled split.")),
        _step(
            "features",
            "2. Frozen features",
            "The MS-Celeb-1M backbone was trained for face recognition, not for "
            "expressions. It is used exactly as published: no fine-tuning, no "
            "augmentation ladder, one deterministic view.",
            image=imaging.data_url(view),
            facts=[F("feature", "512-d, L2-normalised",
                     r"z\in\mathbb{R}^{512}")],
        ),
        _step(
            "means",
            "3. Nearest class mean",
            "For each expression, the class mean is the average feature of the "
            "labelled images of that class. The prediction is the closest mean.",
            formula=(r"p(c\mid x)=\mathrm{softmax}\left("
                     r"\cos(z,\mu_c)/0.02\right)"),
            probs=_table(probs, k=7),
            facts=[
                F("class means from", f"{models.FROZEN_BUDGET} labelled images"),
                F("best class", CLASSES[top], r"\arg\max_c"),
                F("cosine to that mean", f"{sims[top]:.3f}",
                  r"\cos(z,\mu_c)"),
                F("softmax temperature", str(models.FROZEN_T), r"\tau"),
            ],
        ),
    ]

    return {
        "kind": "train",
        "model": _model_block(model_id),
        "sample": {"split": entry["split"], "idx": entry["idx"],
                   "human_label": label},
        "prediction": {"label": CLASSES[top], "confidence": round(probs[top], 4),
                       "accepted": None, "threshold": None},
        "margins": None,
        "steps": steps,
    }


# --------------------------------------------------------------------------
# test page and demo

def explain_test(model_id: str, idx: int, img=None, upload=False):
    if img is None:
        img = imaging.to_pil(dataset.image_bytes(100, "test", idx))
        gold = dataset.table(100, "test").column("label")[idx].as_py()
    else:
        gold = None

    crop = None
    face = None
    if upload:
        box = faces.detect(img)
        crop = faces.square_crop(img, box) if box else imaging.upload_crop(img)
        face = {
            "detected": box is not None,
            "box": [round(v, 1) for v in box[:4]] if box else None,
            "score": round(box[4], 3) if box else None,
        }
        tensor = imaging.tensor_from_pil(crop)
    else:
        tensor = imaging.tensor_from_pil(img)

    probs = models.probs_for(model_id, [tensor])[0]
    top = _argmax(probs)
    spec = models.spec(model_id)
    table = (models.margins(model_id)
             if spec["family"] in ("adacm", "blur") else None)
    margin = table[CLASSES[top]] if table else None

    out = {
        "kind": "demo" if gold is None else "test",
        "model": _model_block(model_id),
        "prediction": {
            "label": CLASSES[top],
            "confidence": round(float(probs[top]), 4),
            "accepted": (float(probs[top]) >= margin["threshold"]) if margin else None,
            "threshold": margin["threshold"] if margin else None,
        },
        "probs": [{"label": c, "p": round(float(p), 4)}
                  for c, p in zip(CLASSES, probs)],
        "top": _table(probs, k=None),
        "margins": table,
    }
    if spec["family"] == "frozen":
        out["similarities"] = [
            {"label": c, "p": round(float(s), 4)}
            for c, s in zip(CLASSES, models.similarity_for([tensor])[0])
        ]
    if gold is not None:
        out["sample"] = {"idx": idx, "gold": CLASSES[int(gold)],
                         "correct": int(gold) == top}
    if upload:
        preview = crop.resize((224, 224), imaging.Image.LANCZOS)
        out["input"] = imaging.data_url(preview)
        out["face"] = face
    return out


def explain_image(model_id: str, raw: bytes):
    return explain_test(model_id, -1, imaging.to_pil(raw), upload=True)
