"""Single-image / folder inference for a trained Ada-CM checkpoint."""

import argparse
import glob
import os

import numpy as np
from PIL import Image
import torch

from utils import EMOTIONS, ROOT, get_device, load_model, make_test_transform


def describe(probs, topk=3, threshold=0.0):
    pred = int(probs.argmax())
    top = np.argsort(probs)[::-1][:topk]
    top_str = ", ".join(f"{EMOTIONS[k]} {probs[k]:.3f}" for k in top)
    flag = "  (low confidence: defer to a human)" if probs[pred] < threshold else ""
    return pred, top_str, flag


@torch.no_grad()
def predict_image(model, path, device, transform):
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    logits, _ = model(x)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()[0]


def main():
    p = argparse.ArgumentParser(description="Inference on a single image or a folder of images")
    p.add_argument("--ckpt", type=str,
                   default=str(ROOT / "outputs" / "faithful" / "n400_seed5" / "best.pt"))
    p.add_argument("--image", type=str, help="single image path")
    p.add_argument("--folder", type=str, help="folder of images for batched prediction")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--threshold", type=float, default=0.0,
                   help="flag predictions below this confidence")
    p.add_argument("--raw", action="store_true", help="use raw student weights instead of EMA")
    args = p.parse_args()

    if not args.image and not args.folder:
        p.error("provide --image or --folder")
    if args.image and args.folder:
        p.error("provide only one of --image or --folder")

    device = get_device()
    model = load_model(args.ckpt, device=device, use_ema=not args.raw)
    transform = make_test_transform()

    if args.folder:
        images = sorted(glob.glob(os.path.join(args.folder, "*.jpg")) +
                        glob.glob(os.path.join(args.folder, "*.png")))
        if not images:
            print("No images found.")
            return
        rows = []
        for path in images:
            probs = predict_image(model, path, device, transform)
            pred, top_str, flag = describe(probs, args.topk, args.threshold)
            rows.append((os.path.basename(path), EMOTIONS[pred], f"{probs[pred]:.4f}", top_str, flag))
            print(f"{os.path.basename(path):>28} -> {EMOTIONS[pred]:>10} ({probs[pred]:.4f})  [{top_str}]{flag}")
        csv_path = os.path.join(args.folder, "predictions.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("image,predicted_emotion,confidence,top3,flagged\n")
            for r in rows:
                f.write(f'{r[0]},{r[1]},{r[2]},"{r[3]}",{bool(r[4])}\n')
        print(f"Saved {csv_path} ({len(rows)} images)")
    else:
        probs = predict_image(model, args.image, device, transform)
        pred, _, flag = describe(probs, args.topk, args.threshold)
        print(f"Image: {args.image}")
        print(f"Predicted: {EMOTIONS[pred]} (confidence {probs[pred]:.4f}){flag}")
        print(f"Top-{args.topk}:")
        for k in np.argsort(probs)[::-1][:args.topk]:
            print(f"  {EMOTIONS[k]:>10}: {probs[k]:.4f}")


if __name__ == "__main__":
    main()
