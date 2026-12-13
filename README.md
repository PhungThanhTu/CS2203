# Semi-supervised FER on RAF-DB with Ada-CM

Course project (CS2203) on **facial expression recognition under missing
labels**. A ResNet-18 is trained on RAF-DB with only 100 / 400 / 2000 / 4000
labelled images; the remaining training images are unlabelled. The method is
**Ada-CM** (Li et al., CVPR 2022) and it is used as the reference method, not
re-implemented as a claim of originality.

The repository holds three things:

| part | what |
|---|---|
| `PAPER/` | the course report (LaTeX, IEEE `ieeeconf`) and the scripts that build its tables and figures |
| `PIPELINE/` | training, evaluation and inference for the reported runs |
| `web/` | demo site: Next.js frontend + FastAPI model service |

Results, protocol, dataset construction, published checkpoints and the demo are
documented in **[DOCUMENTATION.md](DOCUMENTATION.md)**.

## Quick start

### 1. The report (no data needed)

`PAPER/main.pdf` is committed, so it opens as is. To rebuild it:

```powershell
.\gen_pdf.ps1              # tables + pdflatex + bibtex + pdflatex x2
.\gen_pdf.ps1 -NoTables    # skip table regeneration
```

The script finds Python (`-Python` to override) and MiKTeX/TeX Live on PATH.
Table regeneration reads `outputs/**/*.json`, which is committed.

### 2. The demo site (no data needed)

```powershell
.\run-web.ps1              # API on :8888, site on :3000, opens the browser
```

On first run it installs the frontend, builds it and caches the checkpoints
downloaded from the Hugging Face model repos. The **Demo** page works with any
face photo. The **Train** and **Test** pages replay the RAF-DB splits, which are
private (RAF-DB's licence does not allow redistribution); set `HF_TOKEN` to an
account with access to them, or pass a local copy via `data/hf/`.

### 3. Training / evaluation

Two external artefacts are not in the repository:

| artefact | where to put it | how to get it |
|---|---|---|
| RAF-DB (aligned) | `data/rafdb/DATASET/{train,test}/<1..7>/*.jpg` | https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset |
| MS-Celeb-1M ResNet-18 | `models/resnet18_msceleb.pth` | `phungthanhtu/rafdb-fer-checkpoints` → `backbone/resnet18_msceleb.pth` |

Then, from the repository root:

```powershell
python PIPELINE/train.py --dataset data/hf/rafdb-fer-ssl-400 --seed 5 `
  --out outputs/refaug/n400_seed5

python PIPELINE/evaluation.py --ckpt outputs/refaug/n400_seed5/last.pt `
  --dataset data/hf/rafdb-fer-ssl-400 --out outputs/refaug/n400_seed5
```

`PIPELINE/evaluation.py --summary outputs/refaug` aggregates the runs and
`PIPELINE/inference.py` classifies a single image. Python 3.10+ with the
packages in `requirements.txt` (`pip install -r requirements.txt`); a single
8 GB GPU is enough (about 77 min per run).

All paths are resolved from the repository root, so the scripts work from any
working directory.

## Layout

```
PAPER/      report source, figures, generated tables, build script
PIPELINE/   train.py, evaluation.py, inference.py, utils.py
web/        api/ (FastAPI) + frontend/ (Next.js)
tools/      dataset/checkpoint publishing helpers
outputs/    run logs and metrics (checkpoints are on the Hugging Face Hub)
data/       RAF-DB and the parquet splits (not committed)
models/     MS-Celeb-1M ResNet-18 weights (not committed)
```

## Published artefacts

Model repositories (public, one per budget and family, seed 5):
`phungthanhtu/rafdb-fer-adacm-{100,400,2000,4000}`,
`...-adacm-blur-...` and `...-supervised-...`.

Every run of the study — 48 checkpoints (all budgets, seeds 5–7 and the
exploratory arms), the logs, the metrics and the per-run plots — is in
`phungthanhtu/rafdb-fer-checkpoints`, together with the MS-Celeb-1M ResNet-18
backbone (`backbone/resnet18_msceleb.pth`).

Dataset repositories (private, research use only):
`phungthanhtu/rafdb-fer-ssl-{100,400,2000,4000}`.

## Results (three seeds, one blind test evaluation)

| labels | supervised-only | Ada-CM | gain |
|---:|---:|---:|---:|
| 100 | 50.09 ± 2.32 | 64.06 ± 2.20 | **+13.97** |
| 400 | 69.49 ± 1.43 | 73.39 ± 0.81 | +3.90 |
| 2000 | 79.50 ± 0.23 | 80.66 ± 0.27 | +1.16 |
| 4000 | 82.15 ± 0.33 | 82.92 ± 0.15 | +0.77 |

Adding a Gaussian blur to the unlabelled strong view gives +1.30 at 100 labels
and +0.50 at 400, and nothing measurable at 2000 / 4000.

## Licence / data

RAF-DB is research-only; no images are redistributed here. The code is provided
for the course project.
