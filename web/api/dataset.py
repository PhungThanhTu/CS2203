"""Dataset access: the parquet splits used to train the published checkpoints.

Each split stores the JPEG bytes, the label (-1 for unlabelled rows) and the
relative path, so the API never touches the RAF-DB folder layout.
"""

from functools import lru_cache

import pyarrow.parquet as pq

from .config import DATASET_DIR, CLASSES

SPLITS = ("labeled", "unlabeled", "test")


@lru_cache(maxsize=8)
def table(budget: int, split: str):
    path = DATASET_DIR / f"rafdb-fer-ssl-{budget}" / f"{split}.parquet"
    if not path.exists():
        path = _from_hub(budget, split)
    return pq.read_table(path)


def _from_hub(budget: int, split: str):
    """Fall back to the published split when data/hf is not present."""
    from huggingface_hub import hf_hub_download

    from .config import TOKEN

    return hf_hub_download(f"phungthanhtu/rafdb-fer-ssl-{budget}",
                           f"{split}.parquet", token=TOKEN)


@lru_cache(maxsize=4)
def train_index(budget: int):
    """Labelled rows first, then unlabelled rows (the order the page shows)."""
    rows = []
    for split in ("labeled", "unlabeled"):
        t = table(budget, split)
        paths = t.column("path").to_pylist()
        labels = t.column("label").to_pylist()
        for i, (p, y) in enumerate(zip(paths, labels)):
            rows.append({
                "split": split,
                "idx": i,
                "path": p,
                "label": None if y is None or y < 0 else int(y),
            })
    return rows


@lru_cache(maxsize=4)
def test_index(budget: int = 100):
    t = table(budget, "test")
    paths = t.column("path").to_pylist()
    labels = t.column("label").to_pylist()
    return [{"idx": i, "path": p, "label": int(y)}
            for i, (p, y) in enumerate(zip(paths, labels))]


def image_bytes(budget: int, split: str, idx: int) -> bytes:
    t = table(budget, split)
    if idx < 0 or idx >= t.num_rows:
        raise IndexError(idx)
    return t.column("image")[idx].as_py()


def label_name(label):
    if label is None:
        return None
    return CLASSES[int(label)]


def stats(budget: int):
    t_lab = table(budget, "labeled")
    t_unl = table(budget, "unlabeled")
    t_test = table(budget, "test")
    counts = [0] * len(CLASSES)
    for y in t_lab.column("label").to_pylist():
        counts[int(y)] += 1
    return {
        "labeled": t_lab.num_rows,
        "unlabeled": t_unl.num_rows,
        "test": t_test.num_rows,
        "labeled_per_class": dict(zip(CLASSES, counts)),
    }
