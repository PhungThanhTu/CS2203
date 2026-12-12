"""Faithful re-implementation of Ada-CM (CVPR 2022) on RAF-DB.

Protocol matches the authors' official code (github.com/hangyu94/Ada-CM):
ResNet-18 pretrained on MS-Celeb-1M, 224x224, batch 16, Adam 5e-4,
20 epochs x 800 iterations, EMA teacher (decay 0.999), per-class adaptive
margin with a 0.8 floor, loss = 0.5*CE_lab + CE_pseudo*mask + 0.1*SupCon.
"""

import argparse
import json
import math
import os
import random
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import (NUM_CLASSES, ROOT, HFRafDataset, RAFDataset, SupConLoss,
                   WeightEMA, adaptive_threshold, create_model, evaluate,
                   get_device, list_split, load_hf_splits, load_model,
                   make_strong_transform, make_test_transform,
                   make_weak_transform, mask_generate, save_model,
                   split_labeled)


def build_loaders(args):
    weak_tf = make_weak_transform()
    strong_tf = make_strong_transform(blur_sigma=args.unl_blur, impl=args.aug_impl)
    # The unlabelled strong view is the axis the reference fixes at (3, 5).
    if args.unl_aug == "hard" and args.aug_impl == "tv":
        unl_strong_tf = make_strong_transform(magnitude=9, blur_sigma=args.unl_blur,
                                              impl="tv")
    else:
        unl_strong_tf = strong_tf

    if args.dataset:
        labeled, unlabeled, test = load_hf_splits(args.dataset)
        cls = HFRafDataset
        labels = labeled.labels
        counts = np.bincount(np.asarray(labels), minlength=NUM_CLASSES)
        n_lab, n_unlab, n_test = len(labeled), len(unlabeled), len(test)
    else:
        train_items = list_split("train")
        test_items = list_split("test")
        labeled, unlabeled = split_labeled(train_items, args.n_labeled, args.seed)
        test = test_items
        cls = RAFDataset
        counts = np.bincount([lab for _, lab in labeled], minlength=NUM_CLASSES)
        n_lab, n_unlab, n_test = len(labeled), len(unlabeled), len(test_items)

    labeled_eval_set = cls(labeled, weak_tf)
    if args.lab_aug == "strong":
        labeled_train_set = cls(labeled, weak_tf, strong_transform=strong_tf, mode="strong")
    elif args.lab_aug == "both":
        labeled_train_set = cls(labeled, weak_tf, strong_transform=strong_tf, mode="pair")
    else:
        labeled_train_set = labeled_eval_set

    unlabeled_set = cls(unlabeled, weak_tf, strong_transform=unl_strong_tf)
    test_set = cls(test, make_test_transform())

    nw = args.num_workers
    common = dict(num_workers=nw, pin_memory=True,
                  persistent_workers=(nw > 0), prefetch_factor=4 if nw > 0 else None)
    labeled_loader = DataLoader(labeled_train_set, batch_size=args.batch_size, shuffle=True,
                                drop_last=True, **common)
    if labeled_train_set is labeled_eval_set:
        # margins and monitoring always see weak views, exactly as in the reference
        labeled_eval_loader = labeled_loader
    else:
        labeled_eval_loader = DataLoader(labeled_eval_set, batch_size=args.batch_size,
                                         shuffle=True, drop_last=True, **common)
    unlabeled_loader = None
    if args.method != "supervised":
        unlabeled_loader = DataLoader(unlabeled_set, batch_size=args.batch_size, shuffle=True,
                                      drop_last=True, **common)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False,
                             num_workers=nw, pin_memory=True,
                             persistent_workers=(nw > 0))

    source = args.dataset or f"local split n={args.n_labeled}"
    print(f"#Source: {source}  #Labeled: {n_lab}  per class: {counts.tolist()}  "
          f"lab-aug={args.lab_aug}  unl-aug={args.unl_aug}")
    print(f"#Unlabeled: {n_unlab if args.method != 'supervised' else 0}   #Test: {n_test}")
    return labeled_loader, labeled_eval_loader, unlabeled_loader, test_loader, counts


@torch.no_grad()
def labeled_stats(model, loader, device):
    """Report accuracy on the labelled set and return its logits/targets.

    The reference computes the next epoch's margins from this pass.
    """
    model.eval()
    outs, tgts = [], []
    for x, y in loader:
        x = x.to(device)
        logits, _ = model(x)
        outs.append(logits.float())
        tgts.append(y.to(device))
    outs = torch.cat(outs)
    tgts = torch.cat(tgts)
    acc = (outs.argmax(1) == tgts).float().mean().item()
    return acc, outs, tgts


def train_epoch(labeled_loader, unlabeled_loader, model, ema, optimizer,
                criterion, criterion_simclr, threshold, args, device, teacher=None):
    model.train()
    supervised = unlabeled_loader is None
    distill = teacher is not None
    lab_iter = iter(labeled_loader)
    if not supervised:
        unl_iter = iter(unlabeled_loader)
    meters = {"loss": 0.0, "lx": 0.0, "lu": 0.0, "ls": 0.0,
              "kept": 0.0, "seen": 0.0}
    n = args.train_iteration

    for _ in range(n):
        try:
            batch_x = next(lab_iter)
        except StopIteration:
            lab_iter = iter(labeled_loader)
            batch_x = next(lab_iter)
        if args.lab_aug == "both":
            (inputs_x, inputs_x2), targets_x = batch_x
            inputs_x2 = inputs_x2.to(device, non_blocking=True)
        else:
            inputs_x, targets_x = batch_x
            inputs_x2 = None

        inputs_x = inputs_x.to(device, non_blocking=True)
        targets_x = targets_x.to(device, non_blocking=True)

        output_x, _ = model(inputs_x)
        Lx = criterion(output_x, targets_x).mean()
        if inputs_x2 is not None:
            output_x2, _ = model(inputs_x2)
            Lx = 0.5 * Lx + 0.5 * criterion(output_x2, targets_x).mean()

        if supervised:
            loss = Lx
            Lu = torch.zeros((), device=device)
            Ls = torch.zeros((), device=device)
            mask_count = 0.0
        elif distill:
            # ---- knowledge distillation from a frozen teacher ----
            try:
                (inputs_u, inputs_u2, inputs_strong), _ = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unlabeled_loader)
                (inputs_u, inputs_u2, inputs_strong), _ = next(unl_iter)
            inputs_u = inputs_u.to(device, non_blocking=True)
            inputs_strong = inputs_strong.to(device, non_blocking=True)

            with torch.no_grad():
                teacher_logits, _ = teacher(inputs_u)
            student_logits, _ = model(inputs_strong)
            T = 2.0
            Lu = F.kl_div(F.log_softmax(student_logits / T, dim=1),
                          F.softmax(teacher_logits / T, dim=1),
                          reduction="batchmean") * (T * T)
            Ls = torch.zeros((), device=device)
            loss = 0.5 * Lx + Lu
            mask_count = float(inputs_u.size(0))
        else:
            try:
                (inputs_u, inputs_u2, inputs_strong), _ = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unlabeled_loader)
                (inputs_u, inputs_u2, inputs_strong), _ = next(unl_iter)
            inputs_u = inputs_u.to(device, non_blocking=True)
            inputs_u2 = inputs_u2.to(device, non_blocking=True)
            inputs_strong = inputs_strong.to(device, non_blocking=True)

            # ---- pseudo-labels: two weak views, averaged probabilities ----
            outputs_u, feature_u = model(inputs_u)
            outputs_u2, feature_u2 = model(inputs_u2)
            p = (torch.softmax(outputs_u, dim=1) + torch.softmax(outputs_u2, dim=1)) / 2
            max_probs, max_idx = torch.max(p, dim=1)
            max_idx = max_idx.detach()

            mask = mask_generate(max_probs, max_idx, threshold)
            mask_idx = (mask == 0).nonzero(as_tuple=True)[0]
            features = torch.stack([feature_u[mask_idx], feature_u2[mask_idx]], dim=1)

            if features.shape[0] > 1:
                Ls = criterion_simclr(features)
            else:
                Ls = torch.zeros((), device=device)

            output_strong, _ = model(inputs_strong)
            Lu = (criterion(output_strong, max_idx) * mask).mean()
            loss = 0.5 * Lx + Lu + 0.1 * Ls
            mask_count = float(mask.sum())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.step()

        b = inputs_x.size(0)
        meters["loss"] += loss.item() * b
        meters["lx"] += Lx.item() * b
        meters["lu"] += Lu.item() * b
        meters["ls"] += float(Ls.detach()) * b
        meters["kept"] += mask_count
        meters["seen"] += b

    return {k: v / (n * args.batch_size) for k, v in meters.items()}


def main():
    p = argparse.ArgumentParser(description="Faithful Ada-CM re-implementation on RAF-DB")
    p.add_argument("--method", choices=["adacm", "supervised", "distill"], default="adacm",
                   help="adacm: full method; supervised: labelled data only (control); "
                        "distill: KL from a frozen teacher")
    p.add_argument("--teacher", type=str, default="",
                   help="checkpoint for --method distill (EMA weights are used)")
    p.add_argument("--lab-aug", choices=["weak", "strong", "both"], default="weak",
                   help="augmentation of the labelled view; weak is the reference protocol")
    p.add_argument("--unl-aug", choices=["ref", "hard"], default="ref",
                   help="unlabelled strong view: ref is RandAugment(3,5); hard raises the magnitude to 9 (tv impl only)")
    p.add_argument("--aug-impl", choices=["reference", "tv"], default="reference",
                   help="reference: the authors' RandAugment (magnitude ignored, always Cutout); "
                        "tv: torchvision's parameterised RandAugment (earlier runs)")
    p.add_argument("--unl-blur", type=float, default=0.0,
                   help="max sigma of a Gaussian blur on the unlabelled strong view (0 disables)")
    p.add_argument("--dataset", type=str, default="",
                   help="Hugging Face repo id or local save_to_disk path with "
                        "labeled/unlabeled/test splits; empty uses the local RAF-DB split")
    p.add_argument("--n-labeled", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--train-iteration", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--smoke", type=int, default=0,
                   help="override train-iteration for a quick smoke test")
    args = p.parse_args()

    if args.smoke:
        args.train_iteration = args.smoke
    if not args.out and args.dataset:
        name = os.path.basename(os.path.normpath(args.dataset))
        args.out = os.path.join(str(ROOT), "outputs", "hf", name)
    if not args.out:
        if args.method == "supervised":
            sub = "baseline"
        elif args.method == "distill":
            sub = "distill"
        elif args.lab_aug == "weak" and args.unl_aug == "ref" and args.unl_blur == 0:
            sub = "faithful" if args.aug_impl == "tv" else "refaug"
        elif args.unl_blur > 0:
            sub = os.path.join("aug", f"blur{args.unl_blur:g}")
        else:
            sub = os.path.join("aug", f"{args.lab_aug}-{args.unl_aug}")
        args.out = os.path.join(str(ROOT), "outputs", sub, f"n{args.n_labeled}_seed{args.seed}")
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train.log")
    hist_path = os.path.join(args.out, "history.json")

    logf = open(log_path, "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log("Arguments:", json.dumps(vars(args), indent=2))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    log("Device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    labeled_loader, labeled_eval_loader, unlabeled_loader, test_loader, counts = build_loaders(args)
    if args.dataset:
        args.n_labeled = int(counts.sum())

    model = create_model(pretrained=True).to(device)
    ema_model = create_model(pretrained=True).to(device)
    for param in ema_model.parameters():
        param.requires_grad_(False)
    log(f"ResNet-18/MS-Celeb-1M params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(reduction="none")
    criterion_simclr = SupConLoss(temperature=0.07)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema = WeightEMA(model, ema_model, alpha=args.ema_decay, lr=args.lr)

    threshold = [0.8] * NUM_CLASSES
    history = {"loss": [], "lx": [], "lu": [], "ls": [], "kept_frac": [],
               "train_acc": [], "threshold": [], "epoch_time_s": []}
    last_path = os.path.join(args.out, "last.pt")
    start = time.time()

    # The test split is never touched inside this loop. Epoch-to-epoch monitoring
    # uses only the labelled set, so no test label can influence optimisation,
    # margins, or checkpoint choice.
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        log(f"\nEpoch: [{epoch} | {args.epochs}] LR: {args.lr} "
            f"Threshold=[{', '.join(f'{t:.4f}' for t in threshold)}]")
        meters = train_epoch(labeled_loader, unlabeled_loader, model, ema, optimizer,
                             criterion, criterion_simclr, threshold, args, device)
        train_acc, outs, tgts = labeled_stats(ema_model, labeled_eval_loader, device)
        if args.method == "adacm":
            threshold = adaptive_threshold(outs, tgts, threshold, epoch)
        dt = time.time() - t0

        history["loss"].append(meters["loss"])
        history["lx"].append(meters["lx"])
        history["lu"].append(meters["lu"])
        history["ls"].append(meters["ls"])
        history["kept_frac"].append(meters["kept"] / max(meters["seen"], 1))
        history["train_acc"].append(train_acc)
        history["threshold"].append(list(threshold))
        history["epoch_time_s"].append(round(dt, 1))

        log(f"loss={meters['loss']:.4f} (x {meters['lx']:.3f} / u {meters['lu']:.3f} "
            f"/ s {meters['ls']:.3f})  kept={meters['kept'] / max(meters['seen'], 1):.3f}  "
            f"train(EMA)={train_acc:.4f}  [{dt:.0f}s]")

        torch.save({"arch": "resnet18_msceleb", "state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "meta": {"epoch": epoch, "n_labeled": args.n_labeled,
                             "seed": args.seed}},
                   last_path)
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    elapsed = time.time() - start
    log(f"\nTotal training time: {elapsed / 60:.1f} min")

    # ---- single evaluation of the fixed final model ----
    log("Evaluating the test split once, with the final EMA weights.")
    test_acc = evaluate(ema_model, test_loader, device)
    log(f"Final test (EMA), single evaluation: {test_acc:.4f}")

    history.update({"test_acc_final": test_acc,
                    "n_labeled": args.n_labeled, "seed": args.seed,
                    "train_time_min": round(elapsed / 60, 2), "args": vars(args)})
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    torch.save({"arch": "resnet18_msceleb", "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict(),
                "meta": {"epoch": args.epochs, "test_acc_final": test_acc,
                         "n_labeled": args.n_labeled, "seed": args.seed}},
               last_path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(history["loss"], label="total")
    ax[0].plot(history["lx"], label="CE labelled")
    ax[0].plot(history["lu"], label="CE pseudo")
    ax[0].plot(history["ls"], label="SupCon")
    ax[0].set_xlabel("epoch")
    ax[0].set_title("Losses")
    ax[0].legend()
    ax[1].plot(history["train_acc"])
    ax[1].set_xlabel("epoch")
    ax[1].set_title("Labelled-set accuracy (EMA)")
    ax[2].plot(history["kept_frac"], label="kept")
    ax[2].plot([np.mean(t) for t in history["threshold"]], label="mean $T_c$")
    ax[2].set_xlabel("epoch")
    ax[2].set_title("Margin behaviour")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"Ada-CM RAF-DB, {args.n_labeled} labels, seed {args.seed} "
                 f"(test {test_acc * 100:.2f}%, evaluated once)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=130)
    log("Saved", os.path.join(args.out, "curves.png"))
    logf.close()


if __name__ == "__main__":
    main()
