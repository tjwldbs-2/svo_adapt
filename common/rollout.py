"""Evaluation rollouts: arbitrary policy per (env, slot), optional mid-episode partner switch, full per-step records."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.distributions import Categorical

from .envs import VecCleanUp, build_vec
from .models import ActorCritic, ContextEncoder, ctx_features, CTX_DIM
from .svo import N_PERSONAS


@dataclass(eq=False)
class Policy:
    net: ActorCritic
    encoder: Optional[ContextEncoder] = None
    name: str = ""
    k: int = -1            # persona index for SVO partners, -1 for learners
    greedy: bool = False
    g_bank: Optional[np.ndarray] = None   # (M, 2) real (dirt, apple) pairs; if set, the policy's global input is replaced
    g_mode: str = "none"                  # "shuffle": random bank row each step; "const": bank mean


def load_personas(path: str, dev, ks=None) -> List[Policy]:
    ck = torch.load(path, map_location=dev)
    out = []
    for k in (range(N_PERSONAS) if ks is None else ks):
        net = ActorCritic().to(dev); net.load_state_dict(ck["nets"][k]); net.eval()
        out.append(Policy(net, None, f"{path}:p{k}", int(k)))
    return out


def load_learner(path: str, dev, name: str = "") -> Policy:
    ck = torch.load(path, map_location=dev)
    has_enc = ck.get("encoder") is not None
    net = ActorCritic(ctx_dim=CTX_DIM if has_enc else 0).to(dev); net.load_state_dict(ck["learner"]); net.eval()
    enc = None
    if has_enc:
        enc = ContextEncoder().to(dev); enc.load_state_dict(ck["encoder"]); enc.eval()
    return Policy(net, enc, name or path, -1)


@torch.no_grad()
def run_episode(envs: VecCleanUp, assign: List[Tuple[Policy, Policy]], dev,
                switch: Optional[Tuple[int, List[Tuple[Policy, Policy]]]] = None, hidden_every: int = 0):
    """One synchronised episode. assign[n] = (policy in slot 0, policy in slot 1)."""
    N, Tm = envs.num_envs, envs.max_steps
    assert len(assign) == N
    assign = list(assign)
    rgb, ev, g = envs.reset()
    prev_a = np.zeros((N, 2), np.int64); prev_r = np.zeros((N, 2), np.float32)
    vec = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
    H = torch.zeros(N, 2, 128, device=dev); EH = torch.zeros(N, 2, 64, device=dev)
    rec = {"rew": np.zeros((N, Tm, 2), np.float32), "ev": np.zeros((N, Tm, 2, 4), np.float32),
           "g": np.zeros((N, Tm, 2), np.float32), "act": np.zeros((N, Tm, 2), np.int8),
           "probs": np.full((N, Tm, 2, N_PERSONAS), np.nan, np.float32)}
    hid = [] if hidden_every else None
    for t in range(Tm):
        if switch is not None and t == switch[0]:
            for n, (new, old) in enumerate(zip(switch[1], assign)):
                for s in range(2):
                    if new[s] is not old[s]:
                        H[n, s] = 0; EH[n, s] = 0
            assign = list(switch[1])
        rgb_d = torch.from_numpy(rgb).to(dev); vec_d = torch.from_numpy(vec).to(dev)
        acts = np.zeros((N, 2), np.int64)
        for s in range(2):
            pols = {}
            for n in range(N):
                pols.setdefault(id(assign[n][s]), (assign[n][s], []))[1].append(n)
            for pol, idx in pols.values():
                idx_t = torch.as_tensor(idx, device=dev)
                v_in = vec_d[idx_t, s]
                if pol.g_bank is not None and pol.g_mode != "none":   # input-ablation probe (eval only)
                    v_in = v_in.clone()
                    gb = (pol.g_bank[np.random.randint(len(pol.g_bank), size=len(idx))] if pol.g_mode == "shuffle"
                          else np.repeat(pol.g_bank.mean(0, keepdims=True), len(idx), 0))
                    v_in[:, -2:] = torch.as_tensor(gb, dtype=v_in.dtype, device=dev)
                ctx = None
                if pol.encoder is not None:
                    lg, eh = pol.encoder.step(vec_d[idx_t, s], EH[idx_t, s])
                    EH[idx_t, s] = eh
                    ctx = ctx_features(lg)
                    rec["probs"][idx, t, s] = ctx[:, :N_PERSONAS].cpu().numpy()
                logits, _, h = pol.net.step(rgb_d[idx_t, s], v_in, H[idx_t, s], ctx)
                H[idx_t, s] = h
                a = logits.argmax(-1) if pol.greedy else Categorical(logits=logits).sample()
                acts[idx, s] = a.cpu().numpy()
        if hid is not None and t % hidden_every == 0:
            hid.append(H.cpu().numpy().copy())
        rew, done, ev_step, rgb, ev, g = envs.step(acts)
        rec["rew"][:, t] = rew; rec["ev"][:, t] = ev_step; rec["act"][:, t] = acts
        rec["g"][:, t] = g if not done.any() else rec["g"][:, t - 1]
        prev_a = acts; prev_r = rew
        vec = build_vec(prev_a, prev_r, ev, g[:, None, :].repeat(2, 1))
    if hid is not None:
        rec["hidden"] = np.stack(hid, 1)  # (N, T/every, 2, 128)
    return rec
