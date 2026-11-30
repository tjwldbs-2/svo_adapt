"""Recurrent actor-critic (CNN + GRUCell, optional FiLM context) and the partner context encoder."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .envs import ACT_DIM, VEC_DIM
from .svo import N_PERSONAS

CTX_DIM = N_PERSONAS + 2  # posterior probs, mean theta (0..1), normalised entropy


def _ortho(m, gain=math.sqrt(2)):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(m.weight, gain); nn.init.zeros_(m.bias)


class CNN(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 8, 4), nn.ReLU(),   # 88 -> 21
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),  # 21 -> 9
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),  # 9 -> 7
            nn.Flatten(), nn.Linear(64 * 7 * 7, out_dim), nn.ReLU())
        self.apply(_ortho)

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """x (..., 88, 88, 3) uint8 -> (..., out_dim)."""
        lead = x_uint8.shape[:-3]
        x = x_uint8.reshape(-1, *x_uint8.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
        return self.net(x).reshape(*lead, -1)


class ActorCritic(nn.Module):
    def __init__(self, hidden: int = 128, ctx_dim: int = 0):
        super().__init__()
        self.hidden, self.ctx_dim = hidden, ctx_dim
        self.cnn = CNN(128)
        self.inp = nn.Sequential(nn.Linear(128 + VEC_DIM, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        if ctx_dim > 0:
            self.film = nn.Linear(ctx_dim, 2 * hidden)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)  # starts as identity
        self.pi = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, ACT_DIM))
        self.v = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        for m in (self.inp, self.pi, self.v):
            m.apply(_ortho)
        _ortho(self.pi[-1], 0.01); _ortho(self.v[-1], 1.0)

    manual_gru = False  # True on the meta copy used by common.fused (vmap has no batching rule for gru_cell)

    def init_hidden(self, b: int, device) -> torch.Tensor:
        return torch.zeros(b, self.hidden, device=device)

    def forward(self, rgb, vec, h, ctx=None):  # = step(); needed by torch.func.functional_call
        return self.step(rgb, vec, h, ctx)

    def _gru(self, x, h):
        if not self.manual_gru:
            return self.gru(x, h)
        g = self.gru  # same equations as nn.GRUCell
        gi = F.linear(x, g.weight_ih, g.bias_ih); gh = F.linear(h, g.weight_hh, g.bias_hh)
        ir, iz, inn = gi.chunk(3, -1); hr, hz, hn = gh.chunk(3, -1)
        r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        return (1 - z) * n + z * h

    def _heads(self, h, ctx):
        z = h
        if self.ctx_dim > 0:
            gamma, beta = self.film(ctx).chunk(2, -1)
            z = h * (1 + gamma) + beta
        return self.pi(z), self.v(z).squeeze(-1)

    def step(self, rgb, vec, h, ctx=None):
        """Single step. rgb (B,88,88,3) uint8, vec (B,V), h (B,H) -> logits, value, h_new."""
        x = self.inp(torch.cat([self.cnn(rgb), vec], -1))
        h = self._gru(x, h)
        logits, v = self._heads(h, ctx)
        return logits, v, h

    def forward_seq(self, rgb, vec, h0, resets, ctx=None):
        """rgb (T,B,...), vec (T,B,V), resets (T,B) 1 = new episode starts at t (h zeroed before t)."""
        T = rgb.shape[0]
        x = self.inp(torch.cat([self.cnn(rgb), vec], -1))
        h, hs = h0, []
        for t in range(T):
            h = h * (1.0 - resets[t]).unsqueeze(-1)
            h = self._gru(x[t], h)
            hs.append(h)
        hs = torch.stack(hs)
        logits, v = self._heads(hs, ctx)
        return logits, v, hs


class ContextEncoder(nn.Module):
    """GRU over non-visual, non-privileged features -> categorical posterior over the 9 SVO bins."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Sequential(nn.Linear(VEC_DIM, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, N_PERSONAS)
        self.inp.apply(_ortho); _ortho(self.head, 0.01)

    def init_hidden(self, b: int, device) -> torch.Tensor:
        return torch.zeros(b, self.hidden, device=device)

    def step(self, vec, h):
        h = self.gru(self.inp(vec), h)
        return self.head(h), h

    def forward_seq(self, vec, h0, resets):
        x = self.inp(vec)
        h, out = h0, []
        for t in range(vec.shape[0]):
            h = h * (1.0 - resets[t]).unsqueeze(-1)
            h = self.gru(x[t], h)
            out.append(h)
        return self.head(torch.stack(out))


def ctx_features(logits: torch.Tensor) -> torch.Tensor:
    """posterior logits (...,K) -> [probs, mean theta in 0..1, entropy / log K]."""
    p = F.softmax(logits, -1)
    k = torch.arange(N_PERSONAS, device=logits.device, dtype=p.dtype) / (N_PERSONAS - 1)
    mean = (p * k).sum(-1, keepdim=True)
    ent = -(p * torch.log(p + 1e-8)).sum(-1, keepdim=True) / math.log(N_PERSONAS)
    return torch.cat([p, mean, ent], -1)
