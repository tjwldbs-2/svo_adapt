#!/usr/bin/env python3
"""Zero-shot evaluation of learners against HELD-OUT partners.

Saves per-step records (npz) and a summary CSV per (learner, partner):
  collective return, learner/partner clean & eat, return per 100-step window (adaptation curve),
  encoder identification time (first step after which argmax posterior == true theta for >=50 steps).
Optional --switch-at S: partner replaced mid-episode by the persona at the mirrored theta (8-k) -> recovery.

Example (GPU or CPU inference):
  python eval_zeroshot.py --learners runs/random_s0/learner_final.pt runs/fixed90_s0/learner_final.pt \
     --partners runs/population2/personas_final.pt --episodes 20 --out results/zeroshot/<condition>
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from common.envs import VecCleanUp
from common.rollout import load_learner, load_personas, run_episode

WIN = 100


def ident_time(probs: np.ndarray, k: int, hold: int = 50) -> float:
    """probs (T, K) -> first t s.t. argmax == k for `hold` consecutive steps (nan if never)."""
    if np.isnan(probs).all():
        return np.nan
    ok = probs.argmax(-1) == k
    run = 0
    for t, o in enumerate(ok):
        run = run + 1 if o else 0
        if run >= hold:
            return float(t - hold + 1)
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learners", nargs="+", required=True)
    ap.add_argument("--partners", nargs="+", required=True, help="held-out persona checkpoints")
    ap.add_argument("--thetas", type=int, nargs="+", default=list(range(9)))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=9)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--switch-at", type=int, default=-1)
    ap.add_argument("--hidden-every", type=int, default=10, help="store learner GRU state every k steps (probing)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--g-mode", default="none", choices=["none", "shuffle", "const"],
                    help="replace the LEARNER's global (dirt, apple) input: shuffle = random real value each step")
    ap.add_argument("--g-bank", default="results/zeroshot/random", help="dir of rec_*.npz to draw real (dirt, apple) values from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    envs = VecCleanUp(args.num_envs, args.max_steps)
    dev = torch.device(args.device)
    partners = [p for path in args.partners for p in load_personas(path, dev, args.thetas)]
    rows = []
    for lpath in args.learners:
        L = load_learner(lpath, dev)
        run = os.path.basename(os.path.dirname(lpath))                  # e.g. runs/fixed90_s1/learner_final.pt
        cond, _, sd = run.rpartition("_s")
        cond, lseed = (cond, int(sd)) if sd.isdigit() else (run, 0)
        if args.g_mode != "none":
            import glob
            L.g_bank = np.concatenate([np.load(f)["g"][:, ::10].reshape(-1, 2) for f in glob.glob(f"{args.g_bank}/rec_*.npz")])
            L.g_mode = args.g_mode
        jobs = [(p, e) for p in partners for e in range(args.episodes)]
        for j0 in range(0, len(jobs), args.num_envs):
            batch = jobs[j0:j0 + args.num_envs]
            while len(batch) < args.num_envs:
                batch.append(batch[-1])
            slots = rng.integers(0, 2, args.num_envs)
            assign = [((L, p) if s == 0 else (p, L)) for (p, _), s in zip(batch, slots)]
            switch = None
            if args.switch_at > 0:
                byk = {(q.name.split(":")[0], q.k): q for q in partners}
                new = []
                for (p, _), s in zip(batch, slots):
                    q = byk.get((p.name.split(":")[0], 8 - p.k), p)
                    new.append((L, q) if s == 0 else (q, L))
                switch = (args.switch_at, new)
            rec = run_episode(envs, assign, dev, switch, args.hidden_every)
            n_real = min(args.num_envs, len(jobs) - j0)
            for n in range(n_real):
                p, e = batch[n]; ls, ps = slots[n], 1 - slots[n]
                rew = rec["rew"][n]; coll = rew.sum(-1)
                row = {"condition": cond, "seed": lseed, "learner": lpath, "partner": p.name, "k": p.k, "episode": e,
                       "coll": coll.sum(), "lret": rew[:, ls].sum(), "pret": rew[:, ps].sum(),
                       "lclean": rec["ev"][n, :, ls, 0].sum(), "leat": rec["ev"][n, :, ls, 1].sum(),
                       "pclean": rec["ev"][n, :, ps, 0].sum(), "peat": rec["ev"][n, :, ps, 1].sum(),
                       "ident_t": ident_time(rec["probs"][n, :, ls], p.k)}
                for w in range(args.max_steps // WIN):
                    row[f"w{w}"] = coll[w * WIN:(w + 1) * WIN].sum()
                rows.append(row)
            tag = f"{os.path.basename(os.path.dirname(lpath))}_{j0:05d}"
            np.savez_compressed(os.path.join(args.out, f"rec_{tag}.npz"), slots=slots[:n_real],
                                ks=np.array([b[0].k for b in batch[:n_real]]),
                                **{k: v[:n_real] for k, v in rec.items()})
            print(f"{lpath} {j0 + n_real}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(df.groupby(["learner", "k"])[["coll", "lclean", "leat", "ident_t"]].mean().round(2))
    envs.close()


if __name__ == "__main__":
    main()
