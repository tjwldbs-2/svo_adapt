"""Fused (vmap) execution of K same-architecture ActorCritic nets.

Why: train_personas.py ran 9 small nets one after another (9 forwards per env step, 9 PPO updates per
rollout); kernel-launch overhead dominated. Same idea as the MARL_AIRL speedup (one batched policy call
per step + compiled train step). Parameters are stacked to (K, ...); one Adam over the stacked tensors
is identical to K independent Adams (Adam is elementwise), and gradient clipping is done per persona.
"""
from __future__ import annotations

import copy
from typing import Dict, List

import torch
import torch.nn as nn
from torch.distributions import Categorical
from torch.func import functional_call, stack_module_state, vmap

from .models import ActorCritic

class _Seq(nn.Module):
    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.ac = ac

    def forward(self, rgb, vec, h0, resets):
        return self.ac.forward_seq(rgb, vec, h0, resets)


class FusedNets:
    """K stacked ActorCritic nets (no ctx). Batched calls take inputs shaped (K, M, ...)."""

    def __init__(self, nets: List[ActorCritic], lr: float = 3e-4, eps: float = 1e-5, train: bool = True):
        self.K, self.hidden = len(nets), nets[0].hidden
        assert all(n.ctx_dim == 0 for n in nets)
        base = copy.deepcopy(nets[0]).to("meta")
        base.manual_gru = True
        self.base, self.seq = base, _Seq(base)
        params, _ = stack_module_state(nets)
        self.params = {k: nn.Parameter(v.detach().clone(), requires_grad=train) for k, v in params.items()}
        self.seq_params = {"ac." + k: v for k, v in self.params.items()}
        self.opt = torch.optim.Adam(self.params.values(), lr=lr, eps=eps) if train else None

    # ---- inference ----------------------------------------------------------------------------------
    def step(self, rgb, vec, h):
        f = lambda p, r, v, hh: functional_call(self.base, p, (r, v, hh))
        return vmap(f)(self.params, rgb, vec, h)

    def forward_seq(self, rgb, vec, h0, resets):
        f = lambda p, r, v, hh, rs: functional_call(self.seq, p, (r, v, hh, rs))
        return vmap(f, in_dims=(0, 1, 1, 0, 1), out_dims=(1, 1, 1))(self.seq_params, rgb, vec, h0, resets)

    # ---- (de)serialisation ------------------------------------------------------------------------------
    def state_dicts(self) -> List[Dict[str, torch.Tensor]]:
        return [{k: v[i].detach().clone() for k, v in self.params.items()} for i in range(self.K)]

    def set_lr(self, lr):
        for gr in self.opt.param_groups:
            gr["lr"] = lr

    # ---- PPO ------------------------------------------------------------------------------------------
    def ppo_update(self, st, perm: torch.Tensor, cfg, order=None) -> Dict[str, float]:
        """st: Storage with B = K*M streams; perm (K, M) stream indices of each persona (fixed during the
        rollout). Matches common.ppo.ppo_update run separately per persona (each persona gets its own
        independent minibatch shuffle). `order` (epochs, K, n_pairs) overrides the shuffle (tests)."""
        K, M = perm.shape
        T, L, dev = st.T, cfg.chunk_len, st.device
        nC = T // L
        n_pairs = nC * M
        mb = max(1, n_pairs // cfg.num_minibatches)
        ar = torch.arange(L, device=dev)
        perm_d = perm.to(dev)
        keys = ("pi_loss", "v_loss", "entropy", "approx_kl", "clipfrac")
        acc = {k: torch.zeros((), device=dev) for k in keys}
        n_upd = 0
        plist = list(self.params.values())
        for e in range(cfg.epochs):
            ordr = order[e] if order is not None else torch.stack([torch.randperm(n_pairs) for _ in range(K)])
            ordr = ordr.to(dev)
            for i in range(0, n_pairs, mb):
                sel = ordr[:, i:i + mb]                                   # (K, Mb) pair ids, pair = c*M + j
                c, j = sel // M, sel % M
                b = perm_d.gather(1, j)                                   # (K, Mb) stream ids
                t_idx = (c * L).unsqueeze(1) + ar.view(1, L, 1)           # (K, L, Mb)
                b_idx = b.unsqueeze(1).expand(-1, L, -1)
                g = lambda x: x[t_idx, b_idx].transpose(0, 1)             # -> (L, K, Mb, ...)
                rgb = st.rgb[t_idx.cpu(), b_idx.cpu()].transpose(0, 1).to(dev, non_blocking=True)
                vec, act, old_logp, adv, ret, old_v, resets = (g(st.vec), g(st.act), g(st.logp), g(st.adv),
                                                               g(st.ret), g(st.val), g(st.reset))
                h0 = st.h_in[c * L, b]                                    # (K, Mb, H)
                logits, v, _ = self.forward_seq(rgb, vec, h0, resets)     # (L, K, Mb, ...)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(act)
                ratio = torch.exp(logp - old_logp)
                dims = (0, 2)
                adv_n = (adv - adv.mean(dims, keepdim=True)) / (adv.std(dims, keepdim=True) + 1e-8)
                pi_k = -torch.min(ratio * adv_n, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv_n).mean(dims)
                v_clip = old_v + (v - old_v).clamp(-cfg.clip, cfg.clip)
                v_k = 0.5 * torch.max((v - ret) ** 2, (v_clip - ret) ** 2).mean(dims)
                ent_k = dist.entropy().mean(dims)
                loss = (pi_k + cfg.vf_coef * v_k - cfg.ent_coef * ent_k).sum()   # personas have disjoint params
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                with torch.no_grad():                                     # per-persona clip_grad_norm_
                    sq = sum(p.grad.reshape(K, -1).pow(2).sum(1) for p in plist)
                    coef = (cfg.max_grad_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
                    for p in plist:
                        p.grad.mul_(coef.view(K, *([1] * (p.dim() - 1))))
                self.opt.step()
                with torch.no_grad():
                    acc["pi_loss"] += pi_k.mean(); acc["v_loss"] += v_k.mean(); acc["entropy"] += ent_k.mean()
                    acc["approx_kl"] += (old_logp - logp).mean()
                    acc["clipfrac"] += ((ratio - 1).abs() > cfg.clip).float().mean()
                n_upd += 1
        return {k: (v / max(n_upd, 1)).item() for k, v in acc.items()}
