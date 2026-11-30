#!/usr/bin/env python3
"""Pick 'stuck' personas from a train_log.csv (P1 stage 3): personas whose behaviour is far from the
theta trend. Uses the last N episodes; linear fit over theta of
  clean share = own clean / (own + partner clean)   and   eat ratio = own eat / (own eat + own clean).
score_k = -(share residual) + (eat-ratio residual)  (= cleans too little and eats too much for its theta)
Flag score > thr. Each flagged persona is re-initialised from its nearest unflagged LOWER-theta neighbour
(upper if k = 0). Prints the --copy-from string for train_personas.py ('' if none).
python select_stuck.py runs/X/train_log.csv [--last 30] [--thr 0.2]"""
import argparse, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("--last", type=int, default=30)
ap.add_argument("--thr", type=float, default=0.2); ap.add_argument("--upto", type=int, default=0,
                help="use episodes up to this one (0 = all)")
a = ap.parse_args()
d = pd.read_csv(a.log)
if a.upto:
    d = d[d.episode <= a.upto]
w = d.tail(a.last); th = np.arange(9)
cl = np.array([w[f"clean_p{k}"].mean() for k in th]); ea = np.array([w[f"eat_p{k}"].mean() for k in th])
pc = np.array([w[f"partner_clean_p{k}"].mean() for k in th])
share, ratio = cl / np.maximum(cl + pc, 1e-6), ea / np.maximum(ea + cl, 1e-6)
res = lambda y: y - np.polyval(np.polyfit(th, y, 1), th)
score = -res(share) + res(ratio)
flag = score > a.thr
print("share", np.round(share, 2), "\neat_ratio", np.round(ratio, 2), "\nscore", np.round(score, 2), file=sys.stderr)
pairs = []
for k in np.nonzero(flag)[0]:
    cand = [j for j in range(k - 1, -1, -1) if not flag[j]] or [j for j in range(k + 1, 9) if not flag[j]]
    if cand:
        pairs.append(f"{k}:{cand[0]}")
print(",".join(pairs))
