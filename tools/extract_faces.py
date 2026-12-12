"""Convert showcase images to JPG and crop the face to a 1:1 square.

    python tools/extract_faces.py test-mages
    python tools/extract_faces.py test-mages --margin 1.4 --size 512

For every image it writes ``<stem>.jpg`` (converted, if needed) and
``<stem>-face.jpg`` (the 1:1 face crop). Files that are already JPG are left
alone; the crop is always written.
"""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.api import faces  # noqa: E402

EXTS = {".webp", ".png", ".jpeg", ".jpg", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--margin", type=float, default=1.35)
    ap.add_argument("--size", type=int, default=512,
                    help="side of the saved crop, 0 keeps the native size")
    args = ap.parse_args()

    names = sorted(n for n in os.listdir(args.folder)
                   if os.path.splitext(n)[1].lower() in EXTS
                   and not n.endswith("-face.jpg"))
    if not names:
        print("no images found")
        return

    for name in names:
        path = os.path.join(args.folder, name)
        stem, ext = os.path.splitext(name)
        img = Image.open(path)
        img = img.convert("RGB")

        jpg = os.path.join(args.folder, stem + ".jpg")
        if ext.lower() != ".jpg" or not os.path.exists(jpg):
            img.save(jpg, quality=95)
            print(f"{name}: converted -> {os.path.basename(jpg)}")

        box = faces.detect(img)
        if box is None:
            print(f"  no face detected in {name}")
            continue
        crop = faces.square_crop(img, box, args.margin)
        if args.size:
            crop = crop.resize((args.size, args.size), Image.LANCZOS)
        out = os.path.join(args.folder, f"{stem}-face.jpg")
        crop.save(out, quality=95)
        x, y, w, h, score = box
        print(f"  face {int(x)},{int(y)} {int(w)}x{int(h)} score {score:.2f}"
              f" -> {os.path.basename(out)} ({crop.width}x{crop.height})")


if __name__ == "__main__":
    main()
