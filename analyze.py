#!/usr/bin/env python3
"""Analyses of the zero-shot evaluation (CPU only, no training).

  1. per-partner returns split into learner / partner share, for every learner condition
  2. variability across the nine held-out partners (mean, SD, CV, worst, best)
  3. state vs partner: learner cleaning per 50-step window by river-pollution bin and partner angle,
     and R^2 of cleaning ~ pollution (+ partner one-hot)            [needs the per-step records rec_*.npz]
  4. global-input ablation vs the unperturbed evaluation (seed-0 learners)

python analyze.py [--records ROOT]   -> results/analysis/*.csv
Summaries are read from results/zeroshot/<condition>/summary.csv and results/global_input_ablation/<mode>/summary.csv.
Per-step records (rec_*.npz, written by eval_zeroshot.py, not in the repository) are read from ROOT/<condition>/.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

CONDITIONS = ["random", "fixed0", "fixed45", "fixed90"]
OUT = "results/analysis"
BINS = [0, .2, .3, .4, .5, 1.01]

ap = argparse.ArgumentParser()
ap.add_argument("--records", default="results/zeroshot", help="root with <condition>/rec_*.npz")
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

d = pd.concat([pd.read_csv(f"results/zeroshot/{c}/summary.csv") for c in CONDITIONS])
print("learner seeds per condition:", d.groupby("condition").seed.nunique().to_dict())

# 1. learner / partner / collective return per partner angle
per = d.groupby(["condition", "k"])[["lret", "pret", "coll", "lclean", "leat", "pclean", "peat"]].mean().round(1)
per.to_csv(f"{OUT}/per_partner_returns.csv")

# 2. variability across partners (per seed, then averaged over seeds)
m = d.groupby(["condition", "seed", "k"]).coll.mean().unstack()
var = pd.DataFrame({"mean": m.mean(1), "sd": m.std(1), "cv": m.std(1) / m.mean(1), "worst": m.min(1), "best": m.max(1)})
m8 = m.drop(columns=0)
var["sd_excl_0deg"], var["cv_excl_0deg"] = m8.std(1), m8.std(1) / m8.mean(1)
var = var.groupby(level=0).mean().round(2)
var["n_seeds"] = d.groupby("condition").seed.nunique()
var.to_csv(f"{OUT}/variability.csv")
print(var.to_string(), "\n")


# 3. cleaning by pollution bin x partner, and R^2
def r2(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rows, r2rows = [], []
for c in CONDITIONS:
    files = glob.glob(f"{args.records}/{c}/rec_*.npz")
    if not files:
        continue
    X, Y, K = [], [], []
    for fn in files:
        f = np.load(fn)
        for n in range(len(f["ks"])):
            k, ls = int(f["ks"][n]), int(f["slots"][n])
            Y += list(f["ev"][n, :, ls, 0].reshape(20, 50).sum(1))   # learner cleaning per 50 steps
            X += list(f["g"][n, :, 0].reshape(20, 50)[:, 0])          # pollution at window start
            K += [k] * 20
    X, Y, K = map(np.asarray, (X, Y, K))
    for a, b in zip(BINS[:-1], BINS[1:]):
        for k in range(9):
            s = (X >= a) & (X < b) & (K == k)
            rows.append({"condition": c, "bin_lo": a, "bin_hi": min(b, 1.0), "partner_k": k, "partner_deg": k * 11.25,
                         "clean_per_50": Y[s].mean() if s.any() else np.nan, "n_windows": int(s.sum())})
    D = np.c_[np.ones_like(X), X, X ** 2]
    r2rows.append({"condition": c, "r2_pollution": r2(D, Y), "r2_pollution_partner": r2(np.c_[D, np.eye(9)[K][:, 1:]], Y)})
if rows:
    pd.DataFrame(rows).to_csv(f"{OUT}/clean_by_pollution_partner.csv", index=False)
    r2df = pd.DataFrame(r2rows).round(3)
    r2df.to_csv(f"{OUT}/r2_state_vs_partner.csv", index=False)
    print(r2df.to_string(index=False), "\n")
else:
    print(f"no rec_*.npz under {args.records}/<condition>/ -> state analysis skipped\n")

# 4. global-input ablation (seed-0 learners)
abl = [d[d.seed == 0].groupby(["condition", "k"]).coll.mean().groupby(level=0).mean().rename("original")]
for mode in ("shuffle", "const"):
    p = f"results/global_input_ablation/{mode}/summary.csv"
    if os.path.exists(p):
        a = pd.read_csv(p)
        abl.append(a.groupby(["condition", "k"]).coll.mean().groupby(level=0).mean().rename(mode))
abl = pd.concat(abl, axis=1).dropna().round(0)
abl.to_csv(f"{OUT}/global_input_ablation.csv")
print(abl.to_string())
