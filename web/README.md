# Web showcase

A Next.js site with a Python API that runs the trained models on RAF-DB. Three
pages: **Train**, **Test**, **Demo**.

```
web/
  frontend/         Next.js app (App Router, KaTeX for the formulas)
    app/            /train, /test, /demo
    components/     Nav, Modal, Bars, Steps, Tex, ModelPicker
    public/         method.png (the pipeline diagram)
  api/              FastAPI service
    app.py          routes
    models.py       model registry, checkpoints, frozen head, margins
    dataset.py      parquet splits
    imaging.py      transforms, encoders
    pipeline.py     the explain payloads
    warmup.py       pre-download weights, build caches
    cache/          margins_<M>.json, means_4000.pt, frozen_metrics.json
```

## Run it

Two processes. The API first:

```powershell
conda activate cv
python -m web.api.warmup                                   # once
python -m uvicorn web.api.app:app --port 8888
```

Then the site:

```powershell
cd web/frontend
npm install                                                # once
npm run dev
```

Open <http://localhost:3000>.

> Port 8888, not 8000: Windows reserves 7010–8280 for Hyper-V on this machine,
> so 8000/8080 fail with `WinError 10013`. If you prefer another port, set
> `NEXT_PUBLIC_API=http://127.0.0.1:<port>` before `npm run dev`.

## The nine models

| id | what | source |
|---|---|---|
| `adacm-100` … `adacm-4000` | Ada-CM, semi-supervised, final EMA weights | `phungthanhtu/rafdb-fer-adacm-<M>` |
| `adacm-blur-100` … `adacm-blur-4000` | Ada-CM with the Gaussian blur in the strong view | `phungthanhtu/rafdb-fer-adacm-blur-<M>` |
| `supervised-100` … `supervised-4000` | supervised-only control, same backbone and labels | `phungthanhtu/rafdb-fer-supervised-<M>` |
| `msceleb` | the MS-Celeb-1M backbone before any RAF-DB training | `models/resnet18_msceleb.pth` |

The frozen model has no trained classifier, so it uses a **nearest class mean**
head fitted on the labelled split: `p(c|x) = softmax(cos(z, μ_c) / 0.02)`, with
means from the 4000-label split. It scores 32.1% on the test split and its
confidences stay between 0.15 and 0.55, which makes it a useful contrast with
the fine-tuned models (all of which sit near 1.000).

The `adacm-blur-*` checkpoints are the blur arm: same method, with a Gaussian
blur (`σ ~ U(0.1, 1.0)`, `p = 0.5`, kernel 5) inserted into the strong view.
Their explain view shows the blur when the draw fires, and their margins are
rebuilt from their own teacher rather than reused from the reference arm.

## What each page does

**Train** — pick a dataset (label budget) and a model, independently. The table
lists every training image, labelled rows first, with search and pagination.
*Explain* runs the chosen model on that image:

- Ada-CM: the padded crop, the two weak views, the averaged pseudo-label, the
  per-class margin `T_c`, then either the strong view with `L_u` or the
  contrastive term with the cosine between the two features; labelled rows also
  show `L_ce`.
- Supervised: one weak view and the cross-entropy branch; unlabelled rows are
  marked as unused.
- Frozen: the deterministic view, the 512-d feature and the class-mean scores.

**Test** — pick a model and optionally a gold class. Each row shows the gold
label, the prediction and the confidence. *Explain* lists all seven classes
with their probabilities, highest first, and, for Ada-CM, whether the winner
clears that class's margin.

**Demo** — pick a model, drop in a face, press *Inference*. The result card
lists all seven classes highest first, and the margin decision (or "no
acceptance rule" for the other families). An image can also be pasted with
Ctrl+V anywhere on the page.

## Where the numbers come from

- Weights: downloaded from Hugging Face and cached by `huggingface_hub`.
- Test metrics come from the run that produced each checkpoint
  (`outputs/refaug|baseline/n<M>_seed5/eval_last.json`); the frozen model's
  metrics are computed once by `warmup.py` and cached.
- Per-class margins are not stored in the checkpoint, so they are rebuilt from
  the final EMA teacher on the labelled split with the deterministic view:
  `T_c = max(0.97 · mean_conf_correct_c / (1 + e^-20), 0.8)`.
- Images are the JPEG bytes inside the parquet splits, so no RAF-DB folder is
  needed at runtime (the splits fall back to the Hub when `data/hf` is absent).
- Uploads in the demo are cropped around the detected face: OpenCV **YuNet**
  (`web/api/assets/yunet_2023mar.onnx`) finds the largest face, the image is
  cropped to a 1:1 square with a 1.35× margin, resized to 224 px and normalised
  with the ImageNet statistics. If no face is found it falls back to a 256 px
  shorter side plus a 224 centre crop. The Test and Train pages keep the
  RAF-DB path of the report (aligned square faces, plain 224 resize) so their
  numbers match the checkpoint metrics.
- `python tools/extract_faces.py test-mages` converts the showcase images to
  JPG and writes `<name>-face.jpg` 1:1 crops with the same detector.

## API

| method | path | purpose |
|---|---|---|
| GET | `/api/models` | the nine models with their metrics |
| GET | `/api/dataset/{M}/stats` | split sizes and per-class quotas |
| GET | `/api/train/{M}/samples` | paged rows, `q`, `only=labeled\|unlabeled` |
| GET | `/api/image/{M}/{split}/{idx}` | one image |
| POST | `/api/train/{M}/explain` | `{split, idx, model}` → pipeline trace |
| GET | `/api/test/samples` | `model`, paging, `label` filter |
| GET | `/api/test/summary` | metrics for one model |
| POST | `/api/test/explain` | `{model, idx}` → distribution + margin |
| POST | `/api/demo` | multipart `model`, `file` |

Interactive docs: <http://127.0.0.1:8888/docs>.

## Notes

- The demo is read-only: uploads are scored in memory and never written to disk.
- `HF_TOKEN` (or the repository `.HFTOKEN`) is only needed for private repos;
  all published model repos are public.
- Formulas are rendered with KaTeX (`components/Tex.jsx`), so `T_c`, `L_u`,
  `\hat{y}` and the like show as real math, not plain text.
