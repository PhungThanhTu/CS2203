# Semi-supervised FER on RAF-DB (Ada-CM reproduction)

Study of **facial expression recognition under missing labels** on RAF-DB, using
**Ada-CM** (Li et al., *Towards Semi-Supervised Deep Facial Expression Recognition
with an Adaptive Confidence Margin*, CVPR 2022) as the reference method.

Only a small, class-balanced subset of the 12,271 training images is labelled
(100 / 400 / 2000 / 4000); the rest is used as unlabeled data. All numbers are
reported on the official 3,068-image test split.

## Layout

```
PIPELINE/              exactly four scripts
  train.py             Ada-CM training loop (20 epochs x 800 iterations)
  evaluation.py        test metrics, calibration, cross-run summary
  inference.py         single-image / folder demo
  utils.py             dataset, ResNet-18/MS-Celeb, SupCon, EMA, margins
PAPER/                 IEEE SPS ieeeconf paper
  main.tex             paper source
  refs.bib             references
  generated/           macros + table bodies produced by scripts/make_tables.py
  figures/             problem illustration + result figures
  scripts/             figure and table generators
outputs/faithful/      one directory per label budget (checkpoints, logs)
outputs/refaug/        final runs: Ada-CM ladder, three seeds per budget
outputs/baseline/      supervised-only control runs
outputs/aug/<arm>/     augmentation arms, e.g. aug/strong-hard/n100_seed5
models/                resnet18_msceleb.pth (173 MB, official checkpoint)
data/rafdb/DATASET/    RAF-DB train/test, seven class folders
data/hf/               parquet splits, mirrors of the Hub datasets
tools/                 make_hf_datasets.py, push_models.py, push_runs.py, extract_faces.py
web/                   demo site: Next.js frontend + FastAPI model service
  frontend/            /train, /test, /demo (see web/README.md)
  api/                 FastAPI: splits, checkpoints, explain payloads
```

## Environment

```powershell
conda create -n cv python=3.10
conda activate cv
pip install -r requirements.txt
```

Runs on a single GPU (RTX 3070 Ti Laptop, 8 GB). Set `KMP_DUPLICATE_LIB_OK=TRUE`
(the scripts do this themselves). `numpy`, `torch`, `torchvision`, `Pillow`,
`scikit-learn`, `matplotlib`, `seaborn`, `pyarrow`, `huggingface_hub`.

Every path in the scripts is resolved from the repository root, so they can be
run from any working directory. `data/` (RAF-DB), `models/` (the MS-Celeb-1M
backbone) and the `.pt` checkpoints are not in the repository; see the README
for where to put them.

## Abbreviations

| short | meaning |
|---|---|
| FER | Facial Expression Recognition |
| SSL | Semi-Supervised Learning |
| **EMA** | **Exponential Moving Average** |
| CE | Cross-Entropy |
| KL | Kullback–Leibler divergence |
| SupCon | Supervised Contrastive loss |
| SimCLR | Simple Contrastive Learning |
| ECE | Expected Calibration Error |
| TTA | Test-Time Augmentation (not used here) |

## Hugging Face datasets

Four private repositories hold the exact splits used in the paper:

| budget | repo |
|---:|---|
| 100 | `phungthanhtu/rafdb-fer-ssl-100` |
| 400 | `phungthanhtu/rafdb-fer-ssl-400` |
| 2000 | `phungthanhtu/rafdb-fer-ssl-2000` |
| 4000 | `phungthanhtu/rafdb-fer-ssl-4000` |

Each repo contains `labeled.parquet`, `unlabeled.parquet`, `test.parquet`,
`manifest.json` and `README.md`. Parquet schema:

| column | type | note |
|---|---|---|
| `image` | binary | JPEG bytes |
| `label` | int64 | 0..6; **-1** for every unlabelled row |
| `path` | string | path relative to `data/rafdb/DATASET` |

Class order: Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral.
Split seed 5, fear quota `M/10` capped at 250.

Use them with `--dataset` (a Hub repo id or a local folder):

```powershell
python PIPELINE/train.py --dataset phungthanhtu/rafdb-fer-ssl-100 `
  --out outputs/hf/n100_seed5

python PIPELINE/evaluation.py --ckpt outputs/hf/n100_seed5/last.pt `
  --dataset phungthanhtu/rafdb-fer-ssl-100 --out outputs/hf/n100_seed5
```

The same files are mirrored under `data/hf/rafdb-fer-ssl-{M}/`, so runs work
offline by passing that path instead of the repo id.

Rebuild and (optionally) push:

```powershell
python tools/make_hf_datasets.py --local   # build data/hf/*
python tools/make_hf_datasets.py           # build + push (needs a write token)
```

## Hugging Face models

The checkpoints behind the paper are published as model repositories, one per
label budget: four for Ada-CM and four for the supervised-only control.

| budget | Ada-CM | supervised-only | Ada-CM acc | sup. acc |
|---:|---|---|---:|---:|
| 100 | `phungthanhtu/rafdb-fer-adacm-100` | `phungthanhtu/rafdb-fer-supervised-100` | 61.73 | 48.17 |
| 400 | `phungthanhtu/rafdb-fer-adacm-400` | `phungthanhtu/rafdb-fer-supervised-400` | 74.28 | 70.80 |
| 2000 | `phungthanhtu/rafdb-fer-adacm-2000` | `phungthanhtu/rafdb-fer-supervised-2000` | 80.64 | 79.73 |
| 4000 | `phungthanhtu/rafdb-fer-adacm-4000` | `phungthanhtu/rafdb-fer-supervised-4000` | 83.08 | 81.78 |

Accuracies are seed 5, the seed that ships in each repo. Each repo holds four
files:

| file | what |
|---|---|
| `model.pt` | final EMA weights + config + class names + metrics |
| `model.py` | standalone `AdaCM` network, `load()`, `predict()` |
| `example.py` | command line demo |
| `README.md` | model card |

Nothing from `PIPELINE/` is needed:

```python
import model
net = model.load("phungthanhtu/rafdb-fer-adacm-4000")
print(model.predict(net, "face.jpg"))   # [('Happiness', 0.99), ...]
```

Rebuild and push:

```powershell
python tools/push_models.py --local                    # Ada-CM, build only
python tools/push_models.py                            # Ada-CM, seed 5
python tools/push_models.py --family supervised        # supervised controls
```

Every run of the study (48 checkpoints: all budgets, seeds 5-7, and the
exploratory arms) is mirrored, with logs and metrics, in the model repository
`phungthanhtu/rafdb-fer-checkpoints`:

```powershell
python tools/push_runs.py --local      # list what would be uploaded
python tools/push_runs.py              # create + upload
```

That repository also carries the pretrained backbone
(`backbone/resnet18_msceleb.pth`), the file to put at
`models/resnet18_msceleb.pth` before training.

## Web demo

`web/` holds a Next.js site with a FastAPI service, three pages (Train, Test,
Demo) and the four checkpoints behind them. See `web/README.md` for details.

```powershell
python -m web.api.warmup                       # once: weights + margin caches
python -m uvicorn web.api.app:app --port 8888  # API
cd web/frontend; npm install; npm run dev      # site on :3000
```

Port 8888 because Windows excludes 7010-8280 here; override the API base with
`NEXT_PUBLIC_API` when running the frontend.

## Protocol (matches the authors' released code)

| Item | Value |
|---|---|
| Backbone | ResNet-18 pretrained on MS-Celeb-1M, 224x224 |
| Head | dropout 0.5, linear on L2-normalised 512-d feature |
| Batch size | 16 images per step: one labelled batch and one unlabelled batch, each of size 16 |
| Optimiser | Adam, lr 5e-4 |
| Schedule | 20 epochs x 800 iterations |
| Margins | per class, `max(0.97 * mean_conf_correct / (1 + e^-epoch), 0.8)` |
| Loss | `0.5 * CE_lab + CE_pseudo * mask + 0.1 * SupCon` (tau = 0.07) |
| Teacher | EMA of weights, decay 0.999 (used for eval and margins) |
| Label split | fear = n/10 (cap 250), other classes share the rest |
| Seed | 5, 6, 7 |

The EMA teacher and the 0.8 clamp are present in the official code but absent
from (or only implicit in) the paper text; both are documented in the paper.

The released `data_split()` in `dataset/raf.py` hard-codes 250 fear labels and
`int((M - 250) / 6)` labels for every other class. That matches the README table
only at `M = 4000`; at `M = 100` the expression is negative and the function
labels almost the whole training set. We therefore follow the README table
(10 / 40 / 200 / 250 fear labels), which is the split the paper reports.

## Commands

Train the four budgets with three seeds (about 77 min each on the laptop GPU):

```powershell
foreach ($n in 100,400,2000,4000) {
  foreach ($s in 5,6,7) {
    python PIPELINE/train.py --dataset data/hf/rafdb-fer-ssl-$n `
      --seed $s --out outputs/refaug/n${n}_seed$s
  }
}
```

The test split is evaluated once, after the last epoch; nothing is selected on
it. `last.pt` is the EMA checkpoint that the reported number comes from.

Supervised-only control (same schedule, no unlabeled data, about 22 min):

```powershell
python PIPELINE/train.py --method supervised --dataset data/hf/rafdb-fer-ssl-400 `
  --seed 5 --out outputs/baseline/n400_seed5
```

Blur arm: a Gaussian blur on the unlabelled strong view only.

```powershell
python PIPELINE/train.py --dataset data/hf/rafdb-fer-ssl-100 --seed 5 `
  --unl-blur 1.0 --out outputs/aug/blur1/n100_seed5
```

Evaluate one checkpoint (EMA weights by default; `--raw` for the student):

```powershell
python PIPELINE/evaluation.py --ckpt outputs/refaug/n4000_seed5/last.pt `
  --dataset data/hf/rafdb-fer-ssl-4000 --out outputs/refaug/n4000_seed5
```

Aggregate all runs (one accuracy per budget, figures):

```powershell
python PIPELINE/evaluation.py --summary outputs/refaug
```

Demo inference:

```powershell
conda run -n cv python PIPELINE/inference.py --ckpt outputs/faithful/n4000_seed5/last.pt `
  --image data/rafdb/DATASET/test/4/test_0003_aligned.jpg
```

## Paper

```powershell
cd PAPER
python scripts/make_tables.py
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

`make_tables.py` reads `outputs/refaug/*/history.json` and `eval_last.json`
(plus `outputs/baseline/*` and `outputs/aug/blur1/*`) and writes
`generated/macros.tex` plus the table bodies, so the paper numbers cannot drift
from the logs. `make_figures.py` builds the problem figure and
`make_method_figure.py` the method schematic.

## Results

Three seeds (5, 6, 7), one run per budget and seed, test split evaluated
exactly once after training. `eval_last.json` in each run directory holds the
full metrics; the paper reads it through `PAPER/scripts/make_tables.py`. The
ladder uses the authors' RandAugment (`--aug-impl reference`).

All runs were regenerated from the HF-format splits
(`data/hf/rafdb-fer-ssl-{M}`, passed via `--dataset`), byte-identical to the
four pushed repositories.

| labels | sup.-only | Ada-CM | gain | paper (best-epoch, 5 seeds) | macro-$F_1$ |
|---|---|---|---|---|---|
| 100 | 50.09 ± 2.32 | 64.06 ± 2.20 | **+13.97** | 62.36 ± 1.10 | 53.43 |
| 400 | 69.49 ± 1.43 | 73.39 ± 0.81 | +3.90 | 74.44 ± 1.53 | 64.17 |
| 2000 | 79.50 ± 0.23 | 80.66 ± 0.27 | +1.16 | 82.05 ± 0.22 | 72.98 |
| 4000 | 82.15 ± 0.33 | 82.92 ± 0.15 | +0.77 | 84.42 ± 0.49 | 75.81 |

The gain over the supervised control is largest at 100 labels (+13.97) and falls
to +0.77 at 4000. That is the evidence that the unlabelled data — not only the
MS-Celeb-1M pretraining — carries the result at low budgets.

Gaussian blur on the unlabelled strong view: 64.06 → **65.36** (+1.30) at 100
labels, 73.39 → 73.89 (+0.50) at 400. The effect is small and consistent, not a
large jump.

The gap to the paper is protocol plus implementation: the published numbers
select the best of twenty epochs on the test split and average five seeds, while
ours are three blind evaluations. At 100 labels the blind number is above the
published mean; elsewhere it is 1.0–1.5 points below.

Training time is about 77 min per run on an idle card.

## Notes

- The reference protocol evaluates the test split after every epoch and reports
  the best one, i.e. it selects on test. We fix the schedule in advance and
  evaluate once, so our numbers are not directly comparable to the published
  best-epoch means; the paper states this explicitly.
- Three seeds (5, 6, 7). The reference averages five seeds. At 100 labels the
  seed spread is about 4.4 points (61.73 / 66.10 / 64.34), larger than the
  paper's std of 1.10.
- The blur arm changes only the unlabelled strong view. Everything else (seed,
  schedule, margin, contrastive term, single final evaluation) is held fixed.
- Blur (three seeds): 100 labels **64.06 ± 2.20 → 65.36 ± 0.47 (+1.30)**;
  400 labels 73.39 ± 0.81 → 73.89 ± 0.53 (+0.50); 2000 labels 80.66 → 80.40
  (−0.26); 4000 labels 82.92 → 82.70 (−0.22). The effect exists only at the two
  low-label budgets; the single-seed +6.55 was not robust.
- The exploratory labelled-branch arms (`strong/ref`, `strong/hard`) were
  **dropped** from the paper: `strong/ref` is unstable (14.90 / 54.17 / 18.74
  across seeds), so it cannot be reported as a quantitative result. The
  qualitative lesson (the labelled branch sets the margins) remains in the
  notes, not in the paper.
- `--method distill --teacher <ckpt>` exists as an optional knowledge-distillation
  arm (KL with T=2 from a frozen checkpoint). It is implemented but not used in
  the paper: no external FER teacher stronger than the 400-label student was
  available, and the internal teacher would leak labels.
