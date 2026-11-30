"""Fused (vmap) persona nets == per-net loop: forward, sequence forward, and one full PPO update.
python tests/test_fused.py [cuda]"""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from common.models import ActorCritic
from common.fused import FusedNets
from common.ppo import PPOCfg, Storage, ppo_update
import common.ppo as ppo_mod


def sub_storage(st, idx):
    """columns idx of a Storage (the per-persona view the old per-net loop trained on)."""
    s = Storage.__new__(Storage)
    s.T, s.B, s.device = st.T, len(idx), st.device
    for name in ("vec", "h_in", "act", "logp", "val", "rew", "done", "reset", "adv", "ret"):
        setattr(s, name, getattr(st, name)[:, idx])
    s.rgb = st.rgb[:, idx.cpu()]
    s.ctx = s.enc_h_in = s.target = None
    return s


dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
K, M, T, L = 3, 4, 100, 50
nets = [ActorCritic().to(dev) for _ in range(K)]
fn = FusedNets(nets)
B = K * M
perm = torch.randperm(B).view(K, M)

# 1. single step
rgb = torch.randint(0, 255, (K, M, 88, 88, 3), dtype=torch.uint8, device=dev)
vec = torch.randn(K, M, 16, device=dev); h = torch.randn(K, M, 128, device=dev)
out = fn.step(rgb, vec, h)
for i, name in enumerate(("logits", "value", "h")):
    ref = torch.stack([nets[k].step(rgb[k], vec[k], h[k])[i] for k in range(K)])
    d = (out[i] - ref).abs().max().item(); print(f"step {name}: max|diff|={d:.2e}"); assert d < 1e-4

# 2. one PPO update on random storage, same minibatch order
st = Storage(T, B, 128, dev)
st.rgb[:] = torch.randint(0, 255, (T, B, 88, 88, 3), dtype=torch.uint8)
st.vec.normal_(); st.h_in.normal_(); st.act[:] = torch.randint(0, 9, (T, B)); st.rew.normal_()
st.val.normal_(); st.reset[0] = 1; st.reset[60] = 0  # resets only at chunk starts
with torch.no_grad():
    for k in range(K):
        idx = perm[k].to(dev)
        lg, v, _ = nets[k].forward_seq(st.rgb[:, idx.cpu()].to(dev), st.vec[:, idx], st.h_in[0, idx], st.reset[:, idx])
        st.logp[:, idx] = torch.distributions.Categorical(logits=lg + 0.1 * torch.randn_like(lg)).log_prob(st.act[:, idx])
st.compute_returns(torch.zeros(B, device=dev), 0.99, 0.95)
cfg = PPOCfg(chunk_len=L, epochs=2, num_minibatches=2)
n_pairs = (T // L) * M
order = torch.stack([torch.stack([torch.randperm(n_pairs) for _ in range(K)]) for _ in range(cfg.epochs)])

# SGD here: Adam normalises tiny float differences up to ~lr scale; Adam over stacked params is elementwise
# and therefore identical to K separate Adams, so SGD checks everything that differs (indexing, loss, clipping).
opts = [torch.optim.SGD(n.parameters(), lr=1e-2) for n in nets]
fn.opt = torch.optim.SGD(fn.params.values(), lr=1e-2)
orig_shuffle = random.shuffle
for k in range(K):
    it = iter([order[e, k].tolist() for e in range(cfg.epochs)])
    def fake(x, it=it):
        o = next(it); base = sorted(x); x[:] = [base[i] for i in o]
    ppo_mod.random.shuffle = fake
    ppo_update(nets[k], opts[k], sub_storage(st, perm[k].to(dev)), cfg)
ppo_mod.random.shuffle = orig_shuffle
fn.ppo_update(st, perm, cfg, order=order)
worst = 0.0
for k, sd in enumerate(fn.state_dicts()):
    for name, p in nets[k].state_dict().items():
        worst = max(worst, (sd[name] - p).abs().max().item())
print(f"after PPO update: max|param diff|={worst:.2e}")
assert worst < 1e-5
print("FUSED OK")
