#!/usr/bin/env python3
"""P1.5 validity gate for the SVO personas.

 1. Monotonicity: each persona k plays with every persona of a REFERENCE checkpoint (another seed if given);
    Spearman rho vs theta, both required:
      clean share  = own clean / (own + partner clean)   (how much of the public good it provides): rho >= 0.9
      eat ratio    = own eat / (own eat + own clean)     (own consumption vs contribution):        rho <= -0.9
 2. Identifiability: logistic regression on 100-step windows of the persona's OBSERVABLE events
    (what a partner sees: its clean/eat counts + dirt/apple) -> confusion matrix (5-fold CV).

Example:
  python validate_personas.py --personas runs/population2/personas_final.pt --reference runs/population0/personas_final.pt \
     --episodes 4 --out results/personas/population2_vs_population0
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from common.envs import VecCleanUp
from common.rollout import load_personas, run_episode
from common.svo import THETAS_DEG

WIN = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", required=True)
    ap.add_argument("--reference", default=None, help="partner checkpoint (default: same as --personas)")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--num-envs", type=int, default=9)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    envs = VecCleanUp(args.num_envs, args.max_steps)
    dev = torch.device(args.device)
    P = load_personas(args.personas, dev)
    R = load_personas(args.reference or args.personas, dev)
    jobs = [(k, j, e) for k in range(9) for j in range(9) for e in range(args.episodes)]
    rows, windows = [], []
    for j0 in range(0, len(jobs), args.num_envs):
        batch = jobs[j0:j0 + args.num_envs]
        pad = batch + [batch[-1]] * (args.num_envs - len(batch))
        rec = run_episode(envs, [(P[k], R[j]) for k, j, _ in pad], dev)
        for n, (k, j, e) in enumerate(batch):
            ev, rew = rec["ev"][n], rec["rew"][n]
            c, a = ev[:, 0, 0].sum(), ev[:, 0, 1].sum()
            cp, apl = ev[:, 1, 0].sum(), ev[:, 1, 1].sum()
            rows.append({"k": k, "theta": THETAS_DEG[k], "ref_k": j, "episode": e, "ret": rew[:, 0].sum(),
                         "partner_ret": rew[:, 1].sum(), "clean": c, "eat": a, "partner_clean": cp, "partner_eat": apl,
                         "clean_share": c / max(c + cp, 1), "eat_share": a / max(a + apl, 1), "eat_ratio": a / max(a + c, 1),
                         "zap": (rec["act"][n, :, 0] == 7).sum()})
            for w in range(args.max_steps // WIN):
                sl = slice(w * WIN, (w + 1) * WIN)
                windows.append([k, ev[sl, 0, 0].sum(), ev[sl, 0, 1].sum(), (rec["act"][n, sl, 0] == 7).sum(),
                                rec["g"][n, sl, 0].mean(), rec["g"][n, sl, 1].mean(), w])
        print(f"{j0 + len(batch)}/{len(jobs)}", flush=True)
    envs.close()
    df = pd.DataFrame(rows); df.to_csv(os.path.join(args.out, "pairs.csv"), index=False)
    per_k = df.groupby("k")[["theta", "ret", "clean", "eat", "clean_share", "eat_share", "eat_ratio", "zap"]].mean()
    per_k.to_csv(os.path.join(args.out, "per_persona.csv"))
    rho_c = spearmanr(per_k["theta"], per_k["clean_share"]).correlation
    rho_e = spearmanr(per_k["theta"], per_k["eat_share"]).correlation
    rho_r = spearmanr(per_k["theta"], per_k["eat_ratio"]).correlation
    print(per_k.round(3))
    print(f"Spearman theta~clean_share={rho_c:.3f}  theta~eat_share={rho_e:.3f}  theta~eat_ratio={rho_r:.3f}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import confusion_matrix
    W = np.array(windows, dtype=np.float32)
    y, X = W[:, 0].astype(int), W[:, 1:]
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    pred = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=5)
    cm = confusion_matrix(y, pred, labels=range(9))
    np.savetxt(os.path.join(args.out, "confusion.csv"), cm, fmt="%d", delimiter=",")
    acc = (pred == y).mean(); adj = (np.abs(pred - y) <= 1).mean()
    print(f"window classifier acc={acc:.3f}  within-1-bin={adj:.3f} (chance 0.111)")
    with open(os.path.join(args.out, "gate.txt"), "w") as f:
        f.write(f"spearman_clean_share={rho_c:.4f}\nspearman_eat_share={rho_e:.4f}\nspearman_eat_ratio={rho_r:.4f}\n"
                f"clf_acc={acc:.4f}\nclf_within1={adj:.4f}\n"
                f"GATE_clean_share={'PASS' if rho_c >= 0.9 else 'FAIL'}\n"
                f"GATE_eat_ratio={'PASS' if rho_r <= -0.9 else 'FAIL'}\n")


if __name__ == "__main__":
    main()
