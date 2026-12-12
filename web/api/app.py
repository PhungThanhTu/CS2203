"""FastAPI service for the Ada-CM showcase.

Everything the pages need: the split tables, the images, and the explain
payloads produced from the published checkpoints.
"""

from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from . import dataset, imaging, models, pipeline
from .config import BUDGETS, CLASSES

app = FastAPI(title="Ada-CM showcase", version="1.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_MODEL = "adacm-4000"
TEST_BUDGET = 100          # the test split is the same for every budget


def _check_budget(budget: int):
    if budget not in BUDGETS:
        raise HTTPException(404, f"unknown budget {budget}")


def _check_model(model_id: str):
    if model_id not in models.BY_ID:
        raise HTTPException(404, f"unknown model {model_id}")


@app.get("/api/health")
def health():
    return {"ok": True, "device": models.DEVICE,
            "models": [s["id"] for s in models.SPECS]}


@app.get("/api/models")
def list_models():
    return models.summary()


@app.get("/api/dataset/{budget}/stats")
def dataset_stats(budget: int):
    _check_budget(budget)
    return dataset.stats(budget)


@app.get("/api/train/{budget}/samples")
def train_samples(budget: int,
                  offset: int = Query(0, ge=0),
                  limit: int = Query(40, ge=1, le=100),
                  q: str = "",
                  only: str = Query("", pattern="^(|labeled|unlabeled)$")):
    _check_budget(budget)
    rows = dataset.train_index(budget)
    if only:
        rows = [r for r in rows if r["split"] == only]
    if q:
        needle = q.lower()
        rows = [r for r in rows if needle in r["path"].lower()]
    page = rows[offset:offset + limit]
    out = []
    for r in page:
        out.append({
            "split": r["split"],
            "idx": r["idx"],
            "path": r["path"],
            "label": dataset.label_name(r["label"]),
            "labeled": r["label"] is not None,
            "thumb": f"/api/image/{budget}/{r['split']}/{r['idx']}",
        })
    return {"total": len(rows), "offset": offset, "limit": limit, "rows": out}


@app.get("/api/image/{budget}/{split}/{idx}")
def image(budget: int, split: str, idx: int):
    _check_budget(budget)
    if split not in ("labeled", "unlabeled", "test"):
        raise HTTPException(404, "unknown split")
    try:
        raw = dataset.image_bytes(budget, split, idx)
    except (IndexError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(content=raw, media_type="image/jpeg")


@app.post("/api/train/{budget}/explain")
def train_explain(budget: int, payload: dict):
    _check_budget(budget)
    split = payload.get("split", "unlabeled")
    idx = int(payload.get("idx", 0))
    model_id = payload.get("model") or DEFAULT_MODEL
    _check_model(model_id)
    try:
        return pipeline.explain_train(budget, split, idx, model_id)
    except (KeyError, IndexError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@lru_cache(maxsize=128)
def _test_page(model_id: str, offset: int, limit: int, label: int):
    rows = dataset.test_index(TEST_BUDGET)
    if label >= 0:
        rows = [r for r in rows if r["label"] == label]
    rows = rows[offset:offset + limit]
    tensors = [imaging.tensor_from_bytes(
        dataset.image_bytes(TEST_BUDGET, "test", r["idx"])) for r in rows]
    probs = models.probs_for(model_id, tensors)
    out = []
    for r, row_probs in zip(rows, probs):
        top = max(range(len(row_probs)), key=lambda i: row_probs[i])
        out.append({
            "idx": r["idx"],
            "path": r["path"],
            "gold": CLASSES[r["label"]],
            "pred": CLASSES[top],
            "confidence": round(float(row_probs[top]), 4),
            "correct": CLASSES[r["label"]] == CLASSES[top],
            "thumb": f"/api/image/{TEST_BUDGET}/test/{r['idx']}",
        })
    return out


@app.get("/api/test/samples")
def test_samples(model: str = DEFAULT_MODEL,
                 offset: int = Query(0, ge=0),
                 limit: int = Query(20, ge=1, le=50),
                 label: int = Query(-1, ge=-1, le=6)):
    _check_model(model)
    rows = dataset.test_index(TEST_BUDGET)
    total = len(rows) if label < 0 else sum(1 for r in rows if r["label"] == label)
    return {"total": total, "offset": offset, "limit": limit,
            "rows": _test_page(model, offset, limit, label)}


@app.get("/api/test/summary")
def test_summary(model: str = DEFAULT_MODEL):
    _check_model(model)
    s = models.spec(model)
    return {
        "model": model,
        "name": s["name"],
        "family": s["family"],
        "budget": s["budget"],
        "total": len(dataset.test_index(TEST_BUDGET)),
        "classes": CLASSES,
        "metrics": models.eval_metrics(model),
    }


@lru_cache(maxsize=1024)
def _explain(model_id: str, idx: int):
    return pipeline.explain_test(model_id, idx)


@app.post("/api/test/explain")
def test_explain(payload: dict):
    model_id = payload.get("model") or DEFAULT_MODEL
    _check_model(model_id)
    idx = int(payload.get("idx", 0))
    try:
        return _explain(model_id, idx)
    except IndexError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/demo")
async def demo(model: str = Form(...), file: UploadFile = File(...)):
    _check_model(model)
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "image larger than 12 MB")
    try:
        return pipeline.explain_image(model, raw)
    except Exception as exc:  # unreadable image
        raise HTTPException(400, f"cannot read image: {exc}") from exc
