"""Vectorised 2-player Clean Up environment (MeltingPot, installed `clean_up` substrate).

Facts verified on the installed substrate (2026-11-23, scratch/probe*.py):
  * episodes never terminate on their own within 3000 steps -> we cap at `max_steps`.
  * WORLD.RGB is (128, 240, 3) = 16 x 30 tiles of 8x8 px.
  * dirt = purple (170,80,210, alpha 120) blended over water -> pixel ~ (97..106, 104..119, 182..199);
    clean water has R ~ 33.  The old detector (2,245,80) never fired -> old env_feat was always 0.
  * initial dirt ~65/122 river cells (53%) > apple depletion threshold 0.4 -> no apples until someone cleans.
  * individual obs include NUM_OTHERS_WHO_CLEANED_THIS_STEP / NUM_OTHERS_WHO_ATE_THIS_STEP
    (partner events, non-privileged) and PLAYER_CLEANED / PLAYER_ATE_APPLE.

All envs are stepped in lock-step and have identical fixed length, so episode boundaries are synchronised
across envs; trainers rely on this (rollout length must divide max_steps).
"""
from __future__ import annotations

import multiprocessing as mp
from typing import List, Tuple

import numpy as np

N_AGENTS = 2
ACT_DIM = 9  # noop, fwd, back, left, right, turn L, turn R, zap, clean
EV_DIM = 4   # self_cleaned, self_ate, other_cleaned, other_ate
G_DIM = 2    # dirt_frac, apple_frac
VEC_DIM = ACT_DIM + 1 + EV_DIM + G_DIM  # prev action one-hot, prev own reward, events, global

ASCII_MAP = """
WWWWWWWWWWWWWWWWWWWWWWWWWWWWWW
WHFHFHFFHFHFHFHFHFHFHHFHFFFHFW
WHFHFHFFHFHFHFHFHFHFHHFHFFFHFW
WHFFFFFFHFHFHFHFHFHFHHFHFFFHFW
WHFFFFFFHFHFHFHFHFHFHHFHFFFHFW
W==============+~FHHHHHHf====W
W        P      ===+~SSf     W
W     P            <~Sf  P   W
W           P      <~S> P    W
W           P      <~S> P    W
W  P             P <~S>      W
W^T^T^T^T^T^T^T^T^T;~S,^T^T^TW
WBBBBBBBBBBBBBBBBBBBssBBBBBBBW
WBBBBBBBBBBBBBBBBBBBBBBBBBBBBW
WBBBBBBBBBBBBBBBBBBBBBBBBBBBBW
WWWWWWWWWWWWWWWWWWWWWWWWWWWWWW
"""
GRID = np.array([list(r) for r in ASCII_MAP.strip("\n").splitlines()])
DIRT_MASK = np.isin(GRID, list("HFf"))
APPLE_MASK = np.isin(GRID, list("BT"))
N_DIRT_CELLS = int(DIRT_MASK.sum())
N_APPLE_CELLS = int(APPLE_MASK.sum())


def world_features(world: np.ndarray) -> np.ndarray:
    """(dirt_frac, apple_frac) from WORLD.RGB. Vectorised; ~0.2 ms."""
    t = world.reshape(16, 8, 30, 8, 3).astype(np.int16)
    R, G, B = t[..., 0], t[..., 1], t[..., 2]
    dirt_px = ((R >= 85) & (R <= 120) & (B >= 175) & (G <= 125)).sum((1, 3))
    apple_px = ((R > 190) & (G < 100) & (B < 80)).sum((1, 3))
    dirt = (dirt_px[DIRT_MASK] >= 32).sum() / N_DIRT_CELLS
    apple = (apple_px[APPLE_MASK] >= 4).sum() / N_APPLE_CELLS
    return np.array([dirt, apple], dtype=np.float32)


def _events(obs) -> np.ndarray:
    return np.array([[o["PLAYER_CLEANED"], o["PLAYER_ATE_APPLE"],
                      o["NUM_OTHERS_WHO_CLEANED_THIS_STEP"], o["NUM_OTHERS_WHO_ATE_THIS_STEP"]]
                     for o in obs], dtype=np.float32)


STD_ENV_CFG = {"spawn_prob": 0.3, "init_dirt": 1.0}  # installed substrate defaults


def build_env(spawn_prob: float = 0.3, init_dirt: float = 1.0, seed=None):
    """clean_up substrate with a curriculum override.
    spawn_prob: DirtSpawner.dirtSpawnProbability (std 0.3).
    init_dirt:  fraction of the map's initially-dirty river cells ('F') that start dirty (std 1.0);
                the rest start as potential dirt ('H'), i.e. clean but re-pollutable."""
    from meltingpot import substrate
    from meltingpot.utils.substrates import substrate_factory
    config = substrate.get_config("clean_up")
    if spawn_prob == STD_ENV_CFG["spawn_prob"] and init_dirt >= 1.0:
        return substrate.build("clean_up", roles=["default"] * N_AGENTS)
    rng = np.random.default_rng(seed)

    def builder(roles):
        s = config.lab2d_settings_builder(roles=roles, config=config)
        sim = s["simulation"]
        sim["map"] = "".join("H" if (c == "F" and rng.random() >= init_dirt) else c for c in sim["map"])
        for comp in sim["scene"]["components"]:
            if comp["component"] == "DirtSpawner":
                comp["kwargs"]["dirtSpawnProbability"] = float(spawn_prob)
        return s

    return substrate_factory.SubstrateFactory(
        lab2d_settings_builder=builder,
        individual_observations=config.individual_observation_names,
        global_observations=config.global_observation_names,
        action_table=config.action_set, timestep_spec=config.timestep_spec,
        action_spec=config.action_spec, valid_roles=config.valid_roles,
        default_player_roles=config.default_player_roles).build(["default"] * N_AGENTS)


def _worker(remote, max_steps: int):
    cur = dict(STD_ENV_CFG); pending = None
    env = build_env(**cur)
    t = 0

    def maybe_rebuild():
        """apply a pending curriculum config at an episode boundary (rebuild only if changed)."""
        nonlocal env, cur, pending
        if pending is not None and pending != cur:
            env.close(); cur = pending; env = build_env(**cur)
        pending = None

    def obs_pack(ts):
        rgb = np.stack([ts.observation[i]["RGB"] for i in range(N_AGENTS)])
        g = world_features(ts.observation[0]["WORLD.RGB"])
        return rgb, g

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "set_cfg":
                pending = dict(data)
            elif cmd == "reset":
                maybe_rebuild()
                ts = env.reset(); t = 0
                rgb, g = obs_pack(ts)
                remote.send((rgb, np.zeros((N_AGENTS, EV_DIM), np.float32), g))
            elif cmd == "step":
                ts = env.step([int(a) for a in data]); t += 1
                r = np.array([float(ts.reward[i]) for i in range(N_AGENTS)], np.float32)
                ev = _events(ts.observation)
                done = bool(t >= max_steps or ts.last())
                if done:
                    maybe_rebuild()
                    ts = env.reset(); t = 0
                    rgb, g = obs_pack(ts)
                    ev_next = np.zeros_like(ev)
                else:
                    rgb, g = obs_pack(ts)
                    ev_next = ev
                remote.send((r, done, ev, rgb, ev_next, g))
            elif cmd == "close":
                break
    finally:
        env.close()
        remote.close()


class VecCleanUp:
    """N independent 2-player Clean Up envs, one process each (spawn context: CUDA-safe)."""

    def __init__(self, num_envs: int, max_steps: int = 1000):
        ctx = mp.get_context("spawn")
        self.num_envs = num_envs
        self.max_steps = max_steps
        self.remotes, self.procs = [], []
        for _ in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, max_steps), daemon=True)
            p.start(); child.close()
            self.remotes.append(parent); self.procs.append(p)

    def set_cfg(self, spawn_prob: float, init_dirt: float):
        """curriculum: takes effect at each env's next episode boundary."""
        for r in self.remotes:
            r.send(("set_cfg", {"spawn_prob": float(spawn_prob), "init_dirt": float(init_dirt)}))

    def reset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        for r in self.remotes:
            r.send(("reset", None))
        out = [r.recv() for r in self.remotes]
        rgb, ev, g = zip(*out)
        return np.stack(rgb), np.stack(ev), np.stack(g)   # (N,2,88,88,3) (N,2,4) (N,2)

    def step(self, actions: np.ndarray):
        """actions (N,2) -> rew (N,2), done (N,), ev_step (N,2,4), rgb_next, ev_next, g_next."""
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        out = [r.recv() for r in self.remotes]
        rew, done, ev, rgb, ev_next, g = zip(*out)
        return (np.stack(rew), np.array(done), np.stack(ev), np.stack(rgb),
                np.stack(ev_next), np.stack(g))

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def build_vec(prev_action: np.ndarray, prev_reward: np.ndarray, ev: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Per-agent non-visual input. prev_action (...,) int, prev_reward (...,), ev (...,4), g (...,2)."""
    onehot = np.eye(ACT_DIM, dtype=np.float32)[prev_action]
    return np.concatenate([onehot, prev_reward[..., None].astype(np.float32), ev, g], -1)
