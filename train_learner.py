#!/usr/bin/env python3
"""Train a learner against frozen SVO partner personas.

Learner conditions (identical architecture, steps and seeds; only the training partner differs):
  random    partner sampled from all nine personas, per env per episode   --partner-mode random
  fixed0    always the 0 deg (individualistic) persona                     --partner-mode fixed --fixed-theta 0
  fixed45   always the 45 deg (cooperative) persona                        --partner-mode fixed --fixed-theta 4
  fixed90   always the 90 deg (altruistic) persona                         --partner-mode fixed --fixed-theta 8
--fixed-theta is the persona index k (angle = 11.25 deg * k); --fixed-seed-idx picks the population when several are given.

Learner objective: collective return r_self + r_partner. The learner's player slot is randomised every episode.

Not used in the midterm report (planned partner-inference learner):
  --encoder                 context encoder that outputs a posterior over the nine angles, conditions the policy (FiLM)
  --int-reward pig          potential-based identification reward  beta * (gamma * Phi_{t+1} - Phi_t),
                            Phi_t = log sum_k y_k * bbar_t(k)  (y = ordinal soft label of the true angle)
  --int-reward pig_ent|pace label-free entropy variant | PACE-style reward (Ma et al. 2024)

Example:
  python train_learner.py --out runs/fixed90_s0 --partners runs/population0/personas_final.pt \
      --partner-mode fixed --fixed-theta 8 --seed 0 --total-steps 10000000 --gamma 0.995
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import time

import numpy as np
import torch
from torch.distributions import Categorical

from common.envs import VecCleanUp, build_vec
from common.models import ActorCritic, ContextEncoder, ctx_features, CTX_DIM
from common.fused import FusedNets
from common.ppo import PPOCfg, Storage, ppo_update, set_seed, CSVLogger
from common.svo import N_PERSONAS, ordinal_target


def load_partner_pool(paths, thetas, dev):
    """-> list of dicts {net, k, seed_idx}; each persona net frozen."""
    pool = []
    for si, p in enumerate(paths):
        ck = torch.load(p, map_location=dev)
        for k in thetas:
            net = ActorCritic().to(dev)
            net.load_state_dict(ck["nets"][k]); net.eval()
            for q in net.parameters():
                q.requires_grad_(False)
            pool.append({"net": net, "k": int(k), "seed_idx": si, "path": p})
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partners", nargs="+", required=True, help="persona checkpoint(s) = training partner seeds")
    ap.add_argument("--train-thetas", type=int, nargs="+", default=list(range(N_PERSONAS)), help="persona indices 0..8")
    ap.add_argument("--partner-mode", choices=["random", "fixed"], default="random")
    ap.add_argument("--fixed-theta", type=int, default=4)
    ap.add_argument("--fixed-seed-idx", type=int, default=0)
    ap.add_argument("--reward", choices=["collective", "self"], default="collective")
    ap.add_argument("--encoder", action="store_true")
    ap.add_argument("--enc-coef", type=float, default=1.0)
    ap.add_argument("--label-sigma", type=float, default=1.0, help="ordinal soft-label width (bins); 0 = one-hot")
    ap.add_argument("--int-reward", choices=["none", "pig", "pig_ent", "pace"], default="none")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--int-anneal-steps", type=int, default=0, help="linear decay of beta to 0 (0 = constant; pace default 1/2 of training)")
    ap.add_argument("--target-tau", type=float, default=0.05)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--rollout", type=int, default=250)
    ap.add_argument("--total-steps", type=int, default=20_000_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-start", type=float, default=0.02)
    ap.add_argument("--ent-end", type=float, default=0.005)
    ap.add_argument("--chunk-len", type=int, default=50)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--save-every", type=int, default=100, help="episodes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.int_reward != "none":
        assert args.encoder, "intrinsic reward needs --encoder"
    if args.int_reward == "pace" and args.int_anneal_steps == 0:
        args.int_anneal_steps = args.total_steps // 2
    N, T = args.num_envs, args.rollout
    assert args.max_steps % T == 0 and T % args.chunk_len == 0

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    envs = VecCleanUp(N, args.max_steps)
    dev = torch.device(args.device)
    thetas = [args.fixed_theta] if args.partner_mode == "fixed" else args.train_thetas
    paths = [args.partners[args.fixed_seed_idx]] if args.partner_mode == "fixed" else args.partners
    pool = load_partner_pool(paths, thetas, dev)
    print(f"partner pool: {len(pool)} policies, thetas={thetas}, seeds={len(paths)}")
    # all frozen partners in one vmap call (each env then reads its own partner's output)
    pfn = FusedNets([d["net"] for d in pool], train=False)
    ar_t = torch.arange(N, device=dev)

    learner = ActorCritic(ctx_dim=CTX_DIM if args.encoder else 0).to(dev)
    opt = torch.optim.Adam(learner.parameters(), lr=args.lr, eps=1e-5)
    enc = enc_opt = tgt = None
    if args.encoder:
        enc = ContextEncoder().to(dev)
        enc_opt = torch.optim.Adam(enc.parameters(), lr=args.lr, eps=1e-5)
        tgt = copy.deepcopy(enc)
        for q in tgt.parameters():
            q.requires_grad_(False)
    cfg = PPOCfg(lr=args.lr, chunk_len=args.chunk_len, gamma=args.gamma)
    st = Storage(T, N, learner.hidden, dev, ctx_dim=CTX_DIM if enc else 0, enc_hidden=enc.hidden if enc else 0)
    if enc:
        st.target = torch.zeros(T, N, N_PERSONAS, device=dev)
    log = CSVLogger(os.path.join(args.out, "train_log.csv"))
    rng = np.random.default_rng(args.seed)
    ar = np.arange(N)

    rgb, ev, g = envs.reset()
    prev_a = np.zeros((N, 2), np.int64); prev_r = np.zeros((N, 2), np.float32)
    vec_all = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
    h = learner.init_hidden(N, dev)
    hp = torch.zeros(N, 128, device=dev)
    he = enc.init_hidden(N, dev) if enc else None
    ht = enc.init_hidden(N, dev) if enc else None
    phi_prev = torch.zeros(N, device=dev)
    total, episode, t_ep, start = 0, 0, 0, time.time()
    order = []

    def potential(logits, y):
        p = torch.softmax(logits, -1)
        if args.int_reward == "pig":
            return torch.log((p * y).sum(-1) + 1e-6)
        if args.int_reward == "pig_ent":
            return (p * torch.log(p + 1e-8)).sum(-1) / math.log(N_PERSONAS)  # = -H/logK
        return (p * y).sum(-1)  # pace: probability of the true persona

    for upd in range(args.total_steps // (N * T)):
        if t_ep == 0:
            while len(order) < N:  # balanced cycling through the partner pool
                order += list(rng.permutation(len(pool)))
            pid, order = np.array(order[:N]), order[N:]
            lslot = rng.integers(0, 2, N)
            k_true = np.array([pool[i]["k"] for i in pid])
            y_np = ordinal_target(k_true, args.label_sigma)
            y = torch.from_numpy(y_np).to(dev)
            pid_t = torch.as_tensor(pid, device=dev)
            ep = {k: np.zeros(N) for k in ("coll", "lret", "pret", "lclean", "leat", "pclean", "peat", "rint")}
            ent_trace, acc_trace = [], []
            if tgt is not None:  # potential of the first observation under the new partner label
                with torch.no_grad():
                    v0 = torch.from_numpy(vec_all[ar, lslot]).to(dev)
                    # target encoder mirrors the online encoder: it consumes obs_0 here, obs_{t+1} below
                    lg, ht = tgt.step(v0, torch.zeros_like(ht))
                    phi_prev = potential(lg, y)
        frac = min(1.0, total / args.total_steps)
        cfg.ent_coef = args.ent_start + frac * (args.ent_end - args.ent_start)
        for o in [opt] + ([enc_opt] if enc_opt else []):
            for gr in o.param_groups:
                gr["lr"] = args.lr * (1 - 0.9 * frac)
        beta = args.beta
        if args.int_anneal_steps > 0:
            beta = args.beta * max(0.0, 1 - total / args.int_anneal_steps)

        for t in range(T):
            rgb_l = torch.from_numpy(rgb[ar, lslot]); rgb_p = torch.from_numpy(rgb[ar, 1 - lslot]).to(dev)
            vec_l = torch.from_numpy(vec_all[ar, lslot]).to(dev); vec_p = torch.from_numpy(vec_all[ar, 1 - lslot]).to(dev)
            st.rgb[t] = rgb_l; st.vec[t] = vec_l; st.h_in[t] = h
            st.reset[t] = 1.0 if t_ep == 0 else 0.0
            with torch.no_grad():
                ctx = None
                if enc:
                    st.enc_h_in[t] = he
                    lg, he = enc.step(vec_l, he)
                    ctx = ctx_features(lg)
                    st.ctx[t] = ctx; st.target[t] = y
                    if t_ep in (49, 199, args.max_steps - 1):
                        ent_trace.append((t_ep, ctx[:, -1].mean().item()))
                        acc_trace.append((t_ep, (lg.argmax(-1).cpu().numpy() == k_true).mean()))
                logits, v, h_new = learner.step(rgb_l.to(dev), vec_l, h, ctx)
                d = Categorical(logits=logits); a = d.sample()
                P = pfn.K  # every pool net on every env, then each env reads its own partner's output
                lp, _, hk = pfn.step(rgb_p.unsqueeze(0).expand(P, *rgb_p.shape), vec_p.unsqueeze(0).expand(P, *vec_p.shape),
                                     hp.unsqueeze(0).expand(P, *hp.shape))
                ap_ = Categorical(logits=lp[pid_t, ar_t]).sample(); hp_new = hk[pid_t, ar_t]
            acts = np.zeros((N, 2), np.int64)
            acts[ar, lslot] = a.cpu().numpy(); acts[ar, 1 - lslot] = ap_.cpu().numpy()
            rew, done, ev_step, rgb, ev, g = envs.step(acts)
            r_l, r_p = rew[ar, lslot], rew[ar, 1 - lslot]
            task_r = r_l + r_p if args.reward == "collective" else r_l
            prev_a = np.where(done[:, None], 0, acts); prev_r = np.where(done[:, None], 0.0, rew)
            vec_all = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
            done_t = torch.from_numpy(done.astype(np.float32)).to(dev)
            r_int = torch.zeros(N, device=dev)
            if args.int_reward != "none":
                with torch.no_grad():
                    vn = torch.from_numpy(vec_all[ar, lslot]).to(dev)
                    lg_t, ht = tgt.step(vn, ht)
                    phi = potential(lg_t, y)
                    if args.int_reward == "pace":
                        r_int = beta * phi
                    else:
                        r_int = beta * (cfg.gamma * phi - phi_prev)
                    r_int = r_int * (1.0 - done_t)
                    phi_prev = phi
                    ht = ht * (1.0 - done_t).unsqueeze(-1)
            st.act[t], st.logp[t], st.val[t] = a, d.log_prob(a), v
            st.rew[t] = torch.from_numpy(task_r.astype(np.float32)).to(dev) + r_int
            st.done[t] = done_t
            ep["coll"] += r_l + r_p; ep["lret"] += r_l; ep["pret"] += r_p; ep["rint"] += r_int.cpu().numpy()
            ep["lclean"] += ev_step[ar, lslot, 0]; ep["leat"] += ev_step[ar, lslot, 1]
            ep["pclean"] += ev_step[ar, 1 - lslot, 0]; ep["peat"] += ev_step[ar, 1 - lslot, 1]
            m = (1.0 - done_t).unsqueeze(-1)
            h = h_new * m; hp = hp_new * m
            if enc:
                he = he * m
            t_ep += 1; total += N
            if done.all():
                t_ep = 0

        with torch.no_grad():
            last_v = torch.zeros(N, device=dev)
            if t_ep != 0:
                ctx = ctx_features(enc.step(torch.from_numpy(vec_all[ar, lslot]).to(dev), he)[0]) if enc else None
                _, last_v, _ = learner.step(torch.from_numpy(rgb[ar, lslot]).to(dev),
                                            torch.from_numpy(vec_all[ar, lslot]).to(dev), h, ctx)
        st.compute_returns(last_v, cfg.gamma, cfg.lam)
        stats = ppo_update(learner, opt, st, cfg, encoder=enc, enc_opt=enc_opt, enc_coef=args.enc_coef)
        if tgt is not None:
            with torch.no_grad():
                for pt, po in zip(tgt.parameters(), enc.parameters()):
                    pt.mul_(1 - args.target_tau).add_(args.target_tau * po)

        if t_ep == 0:
            episode += 1
            row = {"episode": episode, "env_steps": total, "time_min": round((time.time() - start) / 60, 2), "beta": beta}
            for key, v in ep.items():
                row[key] = v.mean()
            for kk in range(N_PERSONAS):
                row[f"coll_k{kk}"] = ep["coll"][k_true == kk].mean() if (k_true == kk).any() else float("nan")
            for tt, e in ent_trace:
                row[f"enc_entropy_t{tt + 1}"] = e
            for tt, acc in acc_trace:
                row[f"enc_acc_t{tt + 1}"] = acc
            row.update(stats)
            log.log(row)
            print(f"[ep {episode} | {total:,} | {row['time_min']} min] coll={row['coll']:.1f} L c{row['lclean']:.0f}/e{row['leat']:.0f} "
                  f"P c{row['pclean']:.0f}/e{row['peat']:.0f} rint={row['rint']:.2f} enc_acc={stats['enc_acc']:.2f}", flush=True)
            if episode % args.save_every == 0:
                save(learner, enc, args, os.path.join(args.out, f"learner_ep{episode}.pt"))
    save(learner, enc, args, os.path.join(args.out, "learner_final.pt"))
    log.close(); envs.close()


def save(learner, enc, args, path):
    torch.save({"learner": learner.state_dict(), "encoder": enc.state_dict() if enc else None, "args": vars(args)}, path)


if __name__ == "__main__":
    main()
