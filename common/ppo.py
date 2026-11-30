"""Recurrent PPO utilities: rollout storage, GAE, chunked-BPTT update."""
from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from .envs import VEC_DIM


@dataclass
class PPOCfg:
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    epochs: int = 4
    num_minibatches: int = 4
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    chunk_len: int = 50


class Storage:
    """[T, B] storage for B recurrent streams. RGB kept on CPU (uint8), the rest on `device`."""

    def __init__(self, T: int, B: int, hidden: int, device, ctx_dim: int = 0, enc_hidden: int = 0):
        self.T, self.B, self.device = T, B, device
        z = lambda *s: torch.zeros(*s, device=device)
        self.rgb = torch.zeros(T, B, 88, 88, 3, dtype=torch.uint8)
        self.vec, self.h_in = z(T, B, VEC_DIM), z(T, B, hidden)
        self.act = torch.zeros(T, B, dtype=torch.long, device=device)
        self.logp, self.val, self.rew, self.done, self.reset = z(T, B), z(T, B), z(T, B), z(T, B), z(T, B)
        self.ctx = z(T, B, ctx_dim) if ctx_dim else None
        self.enc_h_in = z(T, B, enc_hidden) if enc_hidden else None
        self.target = None  # optional (T,B,K) soft labels for the encoder

    def compute_returns(self, last_val: torch.Tensor, gamma: float, lam: float):
        adv = torch.zeros_like(self.rew)
        gae = torch.zeros(self.B, device=self.device)
        for t in reversed(range(self.T)):
            nv = last_val if t == self.T - 1 else self.val[t + 1]
            nonterm = 1.0 - self.done[t]
            delta = self.rew[t] + gamma * nv * nonterm - self.val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        self.adv, self.ret = adv, adv + self.val


def _gather(x, t_idx, b_idx, device):
    out = x[t_idx.cpu(), b_idx.cpu()] if x.device.type == "cpu" else x[t_idx, b_idx]
    return out.to(device, non_blocking=True)


def ppo_update(model, opt, st: Storage, cfg: PPOCfg, encoder=None, enc_opt=None, enc_coef: float = 1.0) -> Dict[str, float]:
    """Chunked BPTT PPO. If `encoder` is given, it is trained with soft-label CE on st.target
    (its output reaches the policy only through the stored, detached ctx)."""
    T, B, L, dev = st.T, st.B, cfg.chunk_len, st.device
    assert T % L == 0, "rollout length must be a multiple of chunk_len"
    n_chunks = T // L
    pairs = [(c, b) for c in range(n_chunks) for b in range(B)]
    mb_size = max(1, len(pairs) // cfg.num_minibatches)
    ar = torch.arange(L, device=dev)
    stats = {"pi_loss": 0., "v_loss": 0., "entropy": 0., "approx_kl": 0., "clipfrac": 0., "enc_loss": 0., "enc_acc": 0.}
    n_upd = 0
    for _ in range(cfg.epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), mb_size):
            mb = pairs[i:i + mb_size]
            c = torch.tensor([p[0] for p in mb], device=dev)
            b = torch.tensor([p[1] for p in mb], device=dev)
            t_idx = (c * L).unsqueeze(0) + ar.unsqueeze(1)          # (L, M)
            b_idx = b.unsqueeze(0).expand(L, -1)
            rgb = _gather(st.rgb, t_idx, b_idx, dev)
            g = lambda x: x[t_idx, b_idx]
            vec, act, old_logp, adv, ret, old_v, resets = g(st.vec), g(st.act), g(st.logp), g(st.adv), g(st.ret), g(st.val), g(st.reset)
            ctx = g(st.ctx) if st.ctx is not None else None
            h0 = st.h_in[c * L, b]
            logits, v, _ = model.forward_seq(rgb, vec, h0, resets, ctx)
            dist = Categorical(logits=logits)
            logp = dist.log_prob(act)
            ratio = torch.exp(logp - old_logp)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            pi_loss = -torch.min(ratio * adv_n, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv_n).mean()
            v_clip = old_v + (v - old_v).clamp(-cfg.clip, cfg.clip)
            v_loss = 0.5 * torch.max((v - ret) ** 2, (v_clip - ret) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            opt.step()
            if encoder is not None:
                enc_logits = encoder.forward_seq(vec, st.enc_h_in[c * L, b], resets)
                y = g(st.target)
                enc_loss = -(y * F.log_softmax(enc_logits, -1)).sum(-1).mean()
                enc_opt.zero_grad(set_to_none=True)
                (enc_coef * enc_loss).backward()
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), cfg.max_grad_norm)
                enc_opt.step()
                stats["enc_loss"] += enc_loss.item()
                stats["enc_acc"] += (enc_logits.argmax(-1) == y.argmax(-1)).float().mean().item()
            with torch.no_grad():
                stats["pi_loss"] += pi_loss.item(); stats["v_loss"] += v_loss.item(); stats["entropy"] += ent.item()
                stats["approx_kl"] += (old_logp - logp).mean().item()
                stats["clipfrac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
            n_upd += 1
    return {k: v / max(n_upd, 1) for k, v in stats.items()}


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CSVLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path, self.f, self.w = path, open(path, "w", newline=""), None

    def log(self, row: Dict):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            self.w.writeheader()
        self.w.writerow(row); self.f.flush()

    def close(self):
        self.f.close()
