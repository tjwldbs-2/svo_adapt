"""CPU-only unit tests (no env processes except test_world_features). Run: python -m pytest -q tests/ or python tests/test_units.py"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from common.svo import SVOShaper, ordinal_target, THETAS_DEG
from common.models import ActorCritic, ContextEncoder, ctx_features, CTX_DIM
from common.envs import world_features, VEC_DIM, build_vec

def test_thetas():
    assert np.allclose(THETAS_DEG, [0, 11.25, 22.5, 33.75, 45, 56.25, 67.5, 78.75, 90])

def test_utility_svo():
    s = SVOShaper(1, "utility")
    out = s(np.array([[1.0, 0.0]]), np.array([[0, 8]]))
    assert np.allclose(out, [[1.0, 1.0]], atol=1e-6)   # selfish keeps own apple; altruist values partner's apple

def test_angle_svo():
    s = SVOShaper(1, "angle", w=0.1)
    out = s(np.array([[1.0, 0.0]]), np.array([[0, 8]]))
    # agent0 (theta 0) earned alone -> theta_R = 0 -> no penalty; agent1 (theta 90) sees theta_R = 90 -> no penalty
    assert np.allclose(out, [[1.0, 0.0]], atol=1e-6)
    s.reset(); out = s(np.array([[1.0, 0.0]]), np.array([[8, 0]]))
    assert out[0, 0] < 1.0 and out[0, 1] < 0.0          # mismatched preferences are penalised

def test_ordinal_target():
    y = ordinal_target(np.array([0, 4, 8]), 1.0)
    assert y.shape == (3, 9) and np.allclose(y.sum(-1), 1) and (y.argmax(-1) == [0, 4, 8]).all()
    assert np.allclose(ordinal_target(np.array([3]), 0)[0], np.eye(9)[3])

def test_models_seq_matches_step():
    torch.manual_seed(0)
    m = ActorCritic(ctx_dim=CTX_DIM); e = ContextEncoder()
    T, B = 6, 3
    rgb = torch.randint(0, 255, (T, B, 88, 88, 3), dtype=torch.uint8); vec = torch.randn(T, B, VEC_DIM)
    resets = torch.zeros(T, B); resets[3, 1] = 1
    he = e.init_hidden(B, "cpu"); lgs = []
    for t in range(T):
        he = he * (1 - resets[t]).unsqueeze(-1); lg, he = e.step(vec[t], he); lgs.append(lg)
    assert torch.allclose(torch.stack(lgs), e.forward_seq(vec, e.init_hidden(B, "cpu"), resets), atol=1e-5)
    ctx = ctx_features(torch.stack(lgs)).detach()
    h = m.init_hidden(B, "cpu"); outs = []
    for t in range(T):
        h = h * (1 - resets[t]).unsqueeze(-1); lo, v, h = m.step(rgb[t], vec[t], h, ctx[t]); outs.append(lo)
    lo_seq, _, _ = m.forward_seq(rgb, vec, m.init_hidden(B, "cpu"), resets, ctx)
    assert torch.allclose(torch.stack(outs), lo_seq, atol=1e-5)

def test_ctx_features():
    f = ctx_features(torch.zeros(2, 9))
    assert f.shape == (2, CTX_DIM) and torch.allclose(f[:, -1], torch.ones(2), atol=1e-4) and torch.allclose(f[:, -2], torch.full((2,), 0.5))

def test_pig_telescopes():
    # sum_t (gamma*Phi_{t+1} - Phi_t) with gamma=1 equals Phi_T - Phi_0, bounded by log 9
    phis = np.log(np.linspace(1/9, 0.95, 50)); r = phis[1:] - phis[:-1]
    assert math.isclose(r.sum(), phis[-1] - phis[0]) and r.sum() <= math.log(9)

def test_build_vec():
    v = build_vec(np.array([[3, 8]]), np.array([[1.0, 0.0]]), np.zeros((1, 2, 4), np.float32), np.zeros((1, 2, 2), np.float32))
    assert v.shape == (1, 2, VEC_DIM) and v[0, 0, 3] == 1 and v[0, 1, 8] == 1 and v[0, 0, 9] == 1

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
