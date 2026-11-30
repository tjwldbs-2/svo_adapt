"""SVO-only personas and reward shaping.

Persona k (k = 0..8) has SVO angle theta_k = k * 11.25 deg (0 = individualistic, 90 = altruistic).
Nothing else (no Big-5 A/C, no env-ratio bonus) differs between personas.

Two shaping forms (choose in the pilot, see PLAN.md):
  angle   (McKee et al. 2020):  U_i = r_i - w * |theta_i - atan2(rbar_j, rbar_i)|
          rbar = accumulating reward trace (lambda) reset every episode; skipped while |rbar| ~ 0.
          NB: theta=0 is penalised whenever the partner earns -> can induce spiteful behaviour.
  utility (linear SVO):         U_i = cos(theta_i) * r_i + sin(theta_i) * r_j
"""
from __future__ import annotations

import numpy as np

N_PERSONAS = 9
THETAS_DEG = np.arange(N_PERSONAS) * 11.25
THETAS_RAD = np.deg2rad(THETAS_DEG)


class SVOShaper:
    def __init__(self, num_envs: int, mode: str = "angle", w: float = 0.1, trace_lambda: float = 0.99):
        assert mode in ("angle", "utility")
        self.mode, self.w, self.lam = mode, w, trace_lambda
        self.trace = np.zeros((num_envs, 2), np.float64)

    def reset(self, env_mask=None):
        if env_mask is None:
            self.trace[:] = 0.0
        else:
            self.trace[env_mask] = 0.0

    def __call__(self, rew: np.ndarray, persona: np.ndarray) -> np.ndarray:
        """rew (N,2) env rewards, persona (N,2) int -> shaped (N,2). Updates the trace first."""
        theta = THETAS_RAD[persona]
        other = rew[:, ::-1]
        if self.mode == "utility":
            return (np.cos(theta) * rew + np.sin(theta) * other).astype(np.float32)
        self.trace = self.lam * self.trace + rew
        r_self, r_other = self.trace, self.trace[:, ::-1]
        theta_r = np.arctan2(r_other, r_self)
        diff = np.abs((theta - theta_r + np.pi) % (2 * np.pi) - np.pi)
        active = (np.abs(r_self) + np.abs(r_other)) > 1e-3
        return (rew - self.w * diff * active).astype(np.float32)


def ordinal_target(k: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Soft label over the 9 ordered SVO bins (Gaussian, width sigma bins). sigma=0 -> one-hot."""
    k = np.asarray(k)
    bins = np.arange(N_PERSONAS)
    if sigma <= 0:
        return np.eye(N_PERSONAS, dtype=np.float32)[k]
    y = np.exp(-0.5 * ((bins[None, :] - k.reshape(-1, 1)) / sigma) ** 2)
    y = y / y.sum(-1, keepdims=True)
    return y.reshape(*k.shape, N_PERSONAS).astype(np.float32)
