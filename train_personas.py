#!/usr/bin/env python3
"""Train the 9 SVO personas jointly as one population (one network per persona).

Every episode the 2N agent slots are filled with a balanced random permutation of persona ids
(each persona gets 2N/9 slots), so a persona's behaviour is shaped by its own SVO, not by a single
co-trainee (fixes bug B3 of the old pairwise 81/121-combination training).

Exploration aids (identical for every persona, gone by mid-training, so the final policy is shaped by
the standard env + pure SVO reward only): --curriculum (clean river, low dirt spawn -> std env) and
--clean-bonus (small per-clean bonus, linearly annealed to 0).

Example:
  python train_personas.py --out runs/population0/stage1 --seed 0 --num-envs 18 --total-steps 5000000 \
      --svo-mode utility --gamma 0.995 --curriculum
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.distributions import Categorical

from common.envs import VecCleanUp, build_vec
from common.models import ActorCritic
from common.fused import FusedNets
from common.ppo import PPOCfg, Storage, set_seed, CSVLogger
from common.svo import N_PERSONAS, THETAS_DEG, SVOShaper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=18, help="must be a multiple of 9")
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--rollout", type=int, default=250, help="must divide max-steps")
    ap.add_argument("--total-steps", type=int, default=30_000_000, help="env steps (all envs)")
    ap.add_argument("--svo-mode", choices=["angle", "utility"], default="angle")
    ap.add_argument("--svo-w", type=float, default=0.1)
    ap.add_argument("--svo-lambda", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-start", type=float, default=0.02)
    ap.add_argument("--ent-end", type=float, default=0.005)
    ap.add_argument("--chunk-len", type=int, default=50)
    ap.add_argument("--gamma", type=float, default=0.99)
    # exploration aids (theta-neutral: identical for all personas, annealed away; the end is the std env + pure SVO)
    ap.add_argument("--clean-bonus", type=float, default=0.0, help="per own clean event, same for every persona")
    ap.add_argument("--bonus-end-frac", type=float, default=0.5, help="bonus decays linearly to 0 at this frac")
    ap.add_argument("--curriculum", action="store_true", help="clean river start + low dirt spawn -> std env")
    ap.add_argument("--curr-end-frac", type=float, default=0.5, help="std env reached at this frac of training")
    ap.add_argument("--curr-spawn0", type=float, default=0.05)
    ap.add_argument("--init", default=None, help="personas checkpoint to continue from (e.g. a pilot's personas_final.pt)")
    ap.add_argument("--copy-from", default="", help="with --init: re-initialise stuck personas from a neighbour, "
                    "e.g. '1:0,6:5' = persona 1 <- weights of 0, persona 6 <- weights of 5 (then trained with own theta)")
    ap.add_argument("--save-every", type=int, default=50, help="episodes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    N, T = args.num_envs, args.rollout
    assert (2 * N) % N_PERSONAS == 0, "2*num_envs must be a multiple of 9 (balanced persona slots)"
    assert args.max_steps % T == 0 and T % args.chunk_len == 0

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    envs = VecCleanUp(N, args.max_steps)          # spawn before CUDA init
    dev = torch.device(args.device)
    nets = [ActorCritic().to(dev) for _ in range(N_PERSONAS)]
    if args.init:
        sds = torch.load(args.init, map_location=dev)["nets"]
        for pair in filter(None, args.copy_from.split(",")):
            dst, src = map(int, pair.split(":")); sds[dst] = sds[src]
        for net, sd in zip(nets, sds):
            net.load_state_dict(sd)
    fn = FusedNets(nets, lr=args.lr)  # 9 nets, one vmap call
    hidden = fn.hidden
    cfg = PPOCfg(lr=args.lr, chunk_len=args.chunk_len, gamma=args.gamma)
    shaper = SVOShaper(N, args.svo_mode, args.svo_w, args.svo_lambda)
    log = CSVLogger(os.path.join(args.out, "train_log.csv"))
    rng = np.random.default_rng(args.seed)

    B = 2 * N  # streams: s = 2*env + slot
    st = Storage(T, B, hidden, dev)
    rgb, ev, g = envs.reset()
    prev_a = np.zeros((N, 2), np.int64); prev_r = np.zeros((N, 2), np.float32)
    vec = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
    h = torch.zeros(B, hidden, device=dev)
    persona = np.zeros((N, 2), np.int64)
    ep_stat = None
    total, episode, t_ep, start = 0, 0, 0, time.time()
    n_updates_total = args.total_steps // (N * T)

    def schedule(frac):
        c = 1.0 if not args.curriculum else min(1.0, round(frac / args.curr_end_frac, 1))  # 0.1-steps
        spawn, init_dirt = args.curr_spawn0 + c * (0.3 - args.curr_spawn0), c
        bonus = args.clean_bonus * max(0.0, 1.0 - frac / args.bonus_end_frac)
        return spawn, init_dirt, bonus

    env_cfg = (0.3, 1.0)
    if args.curriculum:  # first episode already reset in the std env -> rebuild now with the start config
        env_cfg = schedule(0.0)[:2]; envs.set_cfg(*env_cfg); rgb, ev, g = envs.reset()
        vec = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
    bonus = schedule(0.0)[2]

    for upd in range(n_updates_total):
        if t_ep == 0:  # synchronised episode start -> new balanced persona assignment
            persona = rng.permutation(np.repeat(np.arange(N_PERSONAS), B // N_PERSONAS)).reshape(N, 2)
            shaper.reset()
            ep_stat = {k: np.zeros((N, 2)) for k in ("ret", "shaped", "clean", "eat", "zap")}
        frac = min(1.0, total / args.total_steps)
        if t_ep == 0:
            ep_env_cfg = env_cfg                     # config the episode now starting runs in
            spawn, init_dirt, bonus = schedule(frac)
            if args.curriculum and (spawn, init_dirt) != env_cfg:
                env_cfg = (spawn, init_dirt); envs.set_cfg(spawn, init_dirt)  # applies from next episode
        cfg.ent_coef = args.ent_start + frac * (args.ent_end - args.ent_start)
        fn.set_lr(args.lr * (1 - 0.9 * frac))
        # (K, M) stream ids of each persona for this episode
        perm = torch.argsort(torch.as_tensor(persona.reshape(-1)), stable=True).view(N_PERSONAS, -1)
        perm_d = perm.to(dev); pf = perm_d.reshape(-1)

        for t in range(T):
            rgb_t = torch.from_numpy(rgb.reshape(B, 88, 88, 3))
            vec_t = torch.from_numpy(vec.reshape(B, -1)).to(dev)
            st.rgb[t] = rgb_t; st.vec[t] = vec_t; st.h_in[t] = h
            st.reset[t] = 1.0 if t_ep == 0 else 0.0
            act = torch.zeros(B, dtype=torch.long, device=dev)
            logp = torch.zeros(B, device=dev); val = torch.zeros(B, device=dev); h_new = torch.zeros_like(h)
            rgb_dev = rgb_t.to(dev, non_blocking=True)
            with torch.no_grad():
                logits, v, hk = fn.step(rgb_dev[perm_d], vec_t[perm_d], h[perm_d])
                d = Categorical(logits=logits); a = d.sample()
                act[pf], logp[pf], val[pf] = a.reshape(-1), d.log_prob(a).reshape(-1), v.reshape(-1)
                h_new[pf] = hk.reshape(B, -1)
            a_np = act.cpu().numpy().reshape(N, 2)
            rew, done, ev_step, rgb, ev, g = envs.step(a_np)
            shaped = shaper(rew, persona)
            if bonus > 0:
                shaped = shaped + np.float32(bonus) * ev_step[..., 0]
            st.act[t], st.logp[t], st.val[t] = act, logp, val
            st.rew[t] = torch.from_numpy(shaped.reshape(-1)).to(dev)
            st.done[t] = torch.from_numpy(np.repeat(done, 2).astype(np.float32)).to(dev)
            ep_stat["ret"] += rew; ep_stat["shaped"] += shaped
            ep_stat["clean"] += ev_step[..., 0]; ep_stat["eat"] += ev_step[..., 1]
            ep_stat["zap"] += (a_np == 7)
            prev_a = np.where(done[:, None], 0, a_np); prev_r = np.where(done[:, None], 0.0, rew)
            vec = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
            h = h_new * (1.0 - st.done[t]).unsqueeze(-1)
            t_ep += 1
            if done.all():
                t_ep = 0
            total += N

        with torch.no_grad():
            last_v = torch.zeros(B, device=dev)
            if t_ep != 0:
                rgb_dev = torch.from_numpy(rgb.reshape(B, 88, 88, 3)).to(dev)
                vec_t = torch.from_numpy(vec.reshape(B, -1)).to(dev)
                _, v, _ = fn.step(rgb_dev[perm_d], vec_t[perm_d], h[perm_d]); last_v[pf] = v.reshape(-1)
        st.compute_returns(last_v, cfg.gamma, cfg.lam)
        stats = fn.ppo_update(st, perm, cfg)

        if t_ep == 0:  # an episode just finished: log per-persona behaviour
            episode += 1
            row = {"episode": episode, "env_steps": total, "time_min": round((time.time() - start) / 60, 2),
                   "spawn_prob": ep_env_cfg[0], "init_dirt": ep_env_cfg[1], "clean_bonus": bonus}
            for k in range(N_PERSONAS):
                m = persona == k
                part = ep_stat["clean"][:, ::-1][m].mean()
                row[f"ret_p{k}"] = ep_stat["ret"][m].mean()
                row[f"shaped_p{k}"] = ep_stat["shaped"][m].mean()
                row[f"clean_p{k}"] = ep_stat["clean"][m].mean()
                row[f"eat_p{k}"] = ep_stat["eat"][m].mean()
                row[f"zap_p{k}"] = ep_stat["zap"][m].mean()
                row[f"partner_clean_p{k}"] = part
            row["collective_ret"] = ep_stat["ret"].sum(1).mean()
            row.update(stats)
            log.log(row)
            print(f"[ep {episode} | {total:,} steps | {row['time_min']} min | env {ep_env_cfg[0]:.2f}/{ep_env_cfg[1]:.1f} b{bonus:.3f}] collective={row['collective_ret']:.1f} "
                  + " ".join(f"p{k}:c{row[f'clean_p{k}']:.0f}/e{row[f'eat_p{k}']:.0f}" for k in range(N_PERSONAS)), flush=True)
            if episode % args.save_every == 0:
                save(fn, args, os.path.join(args.out, f"personas_ep{episode}.pt"))
    save(fn, args, os.path.join(args.out, "personas_final.pt"))
    log.close(); envs.close()


def save(fn, args, path):
    torch.save({"nets": fn.state_dicts(), "thetas_deg": THETAS_DEG.tolist(), "args": vars(args)}, path)


if __name__ == "__main__":
    main()
