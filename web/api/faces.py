"""Face detection and 1:1 crops for uploaded images.

The detector is OpenCV's YuNet (about 230 kB), shipped in ``assets/`` so the
API has no extra dependency beyond ``opencv-python``.
"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ASSET = Path(__file__).resolve().parent / "assets" / "yunet_2023mar.onnx"
SCORE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.3
MARGIN = 1.35          # square side relative to the detected face box


@lru_cache(maxsize=1)
def _detector():
    return cv2.FaceDetectorYN.create(str(ASSET), "", (320, 320),
                                     SCORE_THRESHOLD, NMS_THRESHOLD, 5000)


def detect(img: Image.Image, max_side: int = 1024):
    """Largest face as ``(x, y, w, h, score)``, or None.

    Large photos are downscaled before detection and the box is scaled back;
    YuNet is trained around 320-640 px faces and misses very large inputs.
    """
    scale = 1.0
    work = img
    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        work = img.resize((max(1, int(img.width * scale)),
                           max(1, int(img.height * scale))), Image.BILINEAR)

    arr = cv2.cvtColor(np.array(work.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    det = _detector()
    det.setInputSize((w, h))
    _, found = det.detect(arr)
    if found is None or not len(found):
        det.setInputSize((w, h))
        det.setScoreThreshold(0.4)
        _, found = det.detect(arr)
        det.setScoreThreshold(SCORE_THRESHOLD)
    if found is None or not len(found):
        return None

    face = max(found, key=lambda f: float(f[2]) * float(f[3]))
    box = [float(v) / scale for v in face[:4]]
    return tuple(box) + (float(face[-1]),)


def square_crop(img: Image.Image, box, margin: float = MARGIN) -> Image.Image:
    """The 1:1 crop around the face box, kept inside the image."""
    x, y, w, h = box[:4]
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * margin
    side = min(side, float(min(img.width, img.height)))
    left = min(max(cx - side / 2.0, 0.0), img.width - side)
    top = min(max(cy - side / 2.0, 0.0), img.height - side)
    return img.crop((int(round(left)), int(round(top)),
                     int(round(left + side)), int(round(top + side))))
