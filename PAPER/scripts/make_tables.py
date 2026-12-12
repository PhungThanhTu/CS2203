"""Generate LaTeX macros and table bodies from the run artefacts.

Runs are discovered as ``<runs>/n<budget>_seed<seed>``; every metric is
aggregated over all seeds found (mean and sample standard deviation).

Usage: python PAPER/scripts/make_tables.py [--runs outputs/refaug]
"""

import argparse
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import statistics

BUDGETS = [100, 400, 2000, 4000]
CLASSES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]
NAMES = {100: "Hundred", 400: "FourHundred", 2000: "TwoThousand", 4000: "FourThousand"}


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def final_acc(hist):
    if not hist:
        return None
    acc = hist.get("test_acc_final")
    if acc is None:  # legacy per-epoch logs
        seq = hist.get("test_acc") or []
        acc = seq[-1] if seq else None
    return float(acc) if acc is not None else None


def load_runs(root, n):
    """All (history, eval) pairs for one budget, one per seed."""
    runs = []
    for d in sorted(glob.glob(os.path.join(root, f"n{n}_seed*"))):
        hist = _read_json(os.path.join(d, "history.json"))
        ev = _read_json(os.path.join(d, "eval_last.json"))
        if final_acc(hist) is not None:
            runs.append((hist, ev))
    return runs


def mean_std(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def acc_pct(hist):
    a = final_acc(hist)
    return a * 100 if a is not None else None


def pm(m, s):
    return f"{m:.2f}$\\pm${s:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "outputs" / "refaug"))
    ap.add_argument("--baseline", default=str(ROOT / "outputs" / "baseline"))
    ap.add_argument("--aug", default=str(ROOT / "outputs" / "aug"))
    ap.add_argument("--out", default=str(ROOT / "PAPER" / "generated"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {n: load_runs(args.runs, n) for n in BUDGETS}
    baseline = {n: load_runs(args.baseline, n) for n in BUDGETS}

    macros = []
    budget_rows, macro_rows, perclass_rows = [], [], []
    gains = []

    for n in BUDGETS:
        runs = data[n]
        name = NAMES[n]
        acc_m, acc_s = mean_std(acc_pct(h) for h, _ in runs)
        macro_m, macro_s = mean_std(e["macro_f1"] for _, e in runs if e)
        ece_m, _ = mean_std(e["calibration"]["ece_10bin"] for _, e in runs if e)
        cc_m, _ = mean_std(e["calibration"]["mean_conf_correct"] for _, e in runs if e)
        cw_m, _ = mean_std(e["calibration"]["mean_conf_wrong"] for _, e in runs if e)

        macros += [
            f"\\newcommand{{\\Acc{name}}}{{{acc_m:.2f}}}",
            f"\\newcommand{{\\Acc{name}Std}}{{{acc_s:.2f}}}",
        ]
        if macro_m is not None:
            macros += [
                f"\\newcommand{{\\Macro{name}}}{{{macro_m * 100:.2f}}}",
                f"\\newcommand{{\\Macro{name}Std}}{{{macro_s * 100:.2f}}}",
                f"\\newcommand{{\\Ece{name}}}{{{ece_m:.3f}}}",
                f"\\newcommand{{\\ConfCorrect{name}}}{{{cc_m:.3f}}}",
                f"\\newcommand{{\\ConfWrong{name}}}{{{cw_m:.3f}}}",
            ]

        sup_runs = baseline[n]
        sup_m, sup_s = mean_std(acc_pct(h) for h, _ in sup_runs)
        sup_f1, sup_f1_s = mean_std(e["macro_f1"] for _, e in sup_runs if e)
        if sup_m is not None:
            gains.append(acc_m - sup_m)
            macros += [
                f"\\newcommand{{\\Sup{name}}}{{{sup_m:.2f}}}",
                f"\\newcommand{{\\Sup{name}Std}}{{{sup_s:.2f}}}",
                f"\\newcommand{{\\Gain{name}}}{{{acc_m - sup_m:+.2f}}}",
            ]
            sup_cell = pm(sup_m, sup_s)
        else:
            sup_cell = "--"

        blur_runs = load_runs(os.path.join(args.aug, "blur1"), n)
        b_m, b_s = mean_std(acc_pct(h) for h, _ in blur_runs)
        b_f1, b_f1_s = mean_std(e["macro_f1"] for _, e in blur_runs if e)
        blur_cell = pm(b_m, b_s) if b_m is not None else "--"

        budget_rows.append(f"{n} & {sup_cell} & {pm(acc_m, acc_s)} & {blur_cell} \\\\")
        macro_rows.append(
            f"{n} & {pm(sup_f1 * 100, sup_f1_s * 100)} & "
            f"{pm(macro_m * 100, macro_s * 100)} & "
            f"{pm(b_f1 * 100, b_f1_s * 100)} \\\\")

    times = [h.get("train_time_min", 0) for n in BUDGETS for h, _ in data[n] if h.get("train_time_min")]
    macros.append(f"\\newcommand{{\\TrainMinutes}}{{{round(sum(times) / len(times)) if times else 0}}}")
    if gains:
        macros.append(f"\\newcommand{{\\GainMean}}{{{sum(gains) / len(gains):+.2f}}}")

    ev_last = next((e for e in (ev for _, ev in data[4000]) if e), None)
    if ev_last is not None:
        cc_m, _ = mean_std(e["calibration"]["mean_conf_correct"] for _, e in data[4000] if e)
        cw_m, _ = mean_std(e["calibration"]["mean_conf_wrong"] for _, e in data[4000] if e)
        macros += [f"\\newcommand{{\\ConfCorrect}}{{{cc_m:.3f}}}",
                   f"\\newcommand{{\\ConfWrong}}{{{cw_m:.3f}}}"]

    blur_data = {n: load_runs(os.path.join(args.aug, "blur1"), n)
                 for n in BUDGETS}
    perclass_blur_rows = []
    for c in CLASSES:
        vals, bvals = [], []
        for n in BUDGETS:
            m, _ = mean_std(e["per_class"][c]["f1"] for _, e in data[n] if e)
            bm, _ = mean_std(e["per_class"][c]["f1"] for _, e in blur_data[n] if e)
            vals.append(f"{m * 100:.1f}" if m is not None else "--")
            bvals.append(f"{bm * 100:.1f}" if bm is not None else "--")
        perclass_rows.append(f"{c} & " + " & ".join(vals) + " \\\\")
        perclass_blur_rows.append(f"{c} & " + " & ".join(bvals) + " \\\\")

    # ---- blur ablation on the faithful implementation ----
    blur_budgets = [100, 400, 2000, 4000]
    for n in blur_budgets:
        name = NAMES[n]
        ref_m, ref_s = mean_std(acc_pct(h) for h, _ in data[n])
        blur_runs = load_runs(os.path.join(args.aug, "blur1"), n)
        b_m, b_s = mean_std(acc_pct(h) for h, _ in blur_runs)
        macros += [f"\\newcommand{{\\BlurRef{name}}}{{{ref_m:.2f}}}",
                   f"\\newcommand{{\\BlurRef{name}Std}}{{{ref_s:.2f}}}"]
        if b_m is not None:
            macros += [f"\\newcommand{{\\Blur{name}}}{{{b_m:.2f}}}",
                       f"\\newcommand{{\\Blur{name}Std}}{{{b_s:.2f}}}",
                       f"\\newcommand{{\\Blur{name}Diff}}{{{b_m - ref_m:+.2f}}}"]

    # ---- exploratory arms with torchvision's RandAugment (dropped) ----

    def wrap(rows, spec, header):
        return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header,
                          "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]) + "\n"

    with open(os.path.join(args.out, "macros.tex"), "w", encoding="utf-8") as f:
        f.write("% Generated by PAPER/scripts/make_tables.py -- do not edit by hand.\n")
        f.write("\n".join(macros) + "\n")
    with open(os.path.join(args.out, "table_budget.tex"), "w", encoding="utf-8") as f:
        f.write(wrap(budget_rows, "lccc",
                     "Labels & Sup.-only & Ada-CM & Ada-CM $+$ blur \\\\"))
    with open(os.path.join(args.out, "table_macro.tex"), "w", encoding="utf-8") as f:
        f.write(wrap(macro_rows, "lccc",
                     "Labels & Sup.-only & Ada-CM & Ada-CM $+$ blur \\\\"))
    with open(os.path.join(args.out, "table_perclass.tex"), "w", encoding="utf-8") as f:
        f.write(wrap(perclass_rows, "lcccc",
                     "Class & $100$ & $400$ & $2000$ & $4000$ \\\\"))
    with open(os.path.join(args.out, "table_perclass_blur.tex"), "w",
              encoding="utf-8") as f:
        f.write(wrap(perclass_blur_rows, "lcccc",
                     "Class & $100$ & $400$ & $2000$ & $4000$ \\\\"))
    print("Wrote", args.out)
    if gains:
        print("mean gain over supervised:", f"{sum(gains) / len(gains):+.2f}")


if __name__ == "__main__":
    main()
