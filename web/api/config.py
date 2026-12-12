"""Shared configuration for the demo API."""

import os
import sys
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent
REPO = WEB_DIR.parents[1]
CACHE_DIR = WEB_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# The training pipeline lives in the repository root; the explain view reuses
# its RandAugment implementation so the demo shows the real strong view.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BUDGETS = [100, 400, 2000, 4000]
HF_USER = "phungthanhtu"
CLASSES = ["Surprise", "Fear", "Disgust", "Happiness",
           "Sadness", "Anger", "Neutral"]
DATASET_DIR = REPO / "data" / "hf"
EVAL_DIR = REPO / "outputs" / "refaug"
EPOCHS = 20
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TOKEN = None
for candidate in (REPO / ".HFTOKEN",):
    if candidate.exists():
        TOKEN = candidate.read_text(encoding="utf-8").strip()
TOKEN = TOKEN or os.environ.get("HF_TOKEN")


def repo_for(budget: int) -> str:
    return f"{HF_USER}/rafdb-fer-adacm-{budget}"
