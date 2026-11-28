"""Is the simulated future exact? (lookahead.py; no model.)

One RoboCasa episode (the evaluated cup task, scene seed SEED) is run three
times with the same fixed, open-loop action sequence (a slow sinusoid
around the initial pose, large enough to sweep the arms over the table):

  P1  plain
  L   at every decision k: sync the twin (lookahead.Twin) to the main env,
      step the twin J decisions ahead with the actions the main env will
      execute, then step the main env
  P2  plain again (reset determinism, for reference)

Checks, at every decision boundary (12 control steps):
  restore:   L vs P1 physics state and camera frame (the lookahead must not
             disturb the main episode; the twin is a separate env)
  lookahead: the state / frame the clone predicted j decisions ahead vs
             the one the main env of L then reaches (the simulated future
             must be the real one)
  reset:     P2 vs P1

    python diag_lookahead.py   # env: SEED, N_DEC, J, VIDEO_DIR
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "launcher"))
sys.path.insert(0, HERE)

from lda.training.trainer_utils.overwatch import PureOverwatch  # noqa: E402

if not hasattr(PureOverwatch, "log"):
    PureOverwatch.log = lambda self, msg, *a, **k: self.info(msg)

os.environ.setdefault("EPISODE_SEED_BASE", os.environ.get("SEED", "1000"))
import seeded_episodes  # noqa: E402

seeded_episodes.install()

from examples.Robocasa_tabletop.eval_files.simulation_env import (  # noqa: E402
    MultiStepConfig, SimulationConfig, VideoConfig, _create_single_env)
import lookahead as LA  # noqa: E402

ENV = "gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
N_DEC = int(os.environ.get("N_DEC", 30))
J = int(os.environ.get("J", 8))
STEPS = 12


def frame_of(obs):
    k = [k for k in obs if k.startswith("video")][0]
    return np.asarray(obs[k])[-1]


def reset_same(ms):
    ms.unwrapped._seeded_episode_k = 0  # seeded_episodes: episode 0 -> scene seed BASE
    v = LA._find(ms, "video_recorder")  # a reset with no step in between has no video file to rename
    if v is not None and v.file_path is not None and not os.path.exists(v.file_path):
        v.file_path = None
    obs, _ = ms.reset()
    return obs


def make_actions(ms, obs0):
    space = ms.action_space
    acts, t = [], np.arange(STEPS * (N_DEC + J))
    for key in space.spaces:
        lo, hi = space[key].low[0], space[key].high[0]
        skey = "state." + key.split(".", 1)[1]
        base = np.asarray(obs0[skey])[-1] if skey in obs0 else (lo + hi) / 2
        dim = base.shape[-1]
        amp = 0.35 * np.minimum(hi - lo, 2.0) / 2
        ph = np.linspace(0, np.pi, dim)
        a = base[None] + amp[None] * np.sin(2 * np.pi * t[:, None] / 150.0 + ph[None])
        acts.append((key, np.clip(a, lo, hi).astype(space[key].dtype)))
    print("action keys:", [(k, a.shape[-1]) for k, a in acts], flush=True)
    return lambda k: {key: a[STEPS * k: STEPS * (k + 1)] for key, a in acts}


def run_plain(ms, act):
    obs = reset_same(ms)
    out = []
    for k in range(N_DEC):
        obs, *_ = ms.step(act(k))
        out.append((LA.physics_state(ms), frame_of(obs)))
    return out


def run_lookahead(ms, act, twin):
    obs = reset_same(ms)
    out, pred, t_la = [], {}, []
    for k in range(N_DEC):
        t0 = time.time()
        tw = twin.sync(ms)
        with LA.RngGuard():
            for j in range(J):
                a = act(k + j)
                for s in range(STEPS):
                    o, *_ = tw.step({key: v[s:s + 1] for key, v in a.items()})
                pred.setdefault(k + j, []).append((j, LA.physics_state(tw), frame_of(o)))
        t_la.append(time.time() - t0)
        obs, *_ = ms.step(act(k))
        out.append((LA.physics_state(ms), frame_of(obs)))
    return out, pred, t_la


def main():
    vid = os.environ.get("VIDEO_DIR")
    cfg = SimulationConfig(env_name=ENV, n_episodes=1, n_envs=1, video=VideoConfig(video_dir=vid),
                           multistep=MultiStepConfig(n_action_steps=STEPS, max_episode_steps=720))
    ms = _create_single_env(cfg, 0)
    obs0 = reset_same(ms)
    act = make_actions(ms, obs0)

    cfg_tw = SimulationConfig(env_name=ENV, n_episodes=1, n_envs=1, video=VideoConfig(video_dir=None),
                              multistep=MultiStepConfig(n_action_steps=STEPS, max_episode_steps=720))
    twin = LA.Twin(lambda: _create_single_env(cfg_tw, 0))
    p1 = run_plain(ms, act)
    lk, pred, t_la = run_lookahead(ms, act, twin)
    p2 = run_plain(ms, act)

    d = lambda a, b: float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
    restore = [(d(a[0], b[0]), d(a[1], b[1])) for a, b in zip(lk, p1)]
    reset = [(d(a[0], b[0]), d(a[1], b[1])) for a, b in zip(p2, p1)]
    la = {j: [] for j in range(J)}
    for k, lst in pred.items():
        if k < N_DEC:
            for j, s, f in lst:
                la[j].append((d(s, lk[k][0]), d(f, lk[k][1])))
    moved = d(p1[0][0], p1[-1][0])
    res = {
        "n_dec": N_DEC, "J": J, "state_dim": int(p1[0][0].size), "state_change_over_episode": moved,
        "restore_max": [max(x[0] for x in restore), max(x[1] for x in restore)],
        "reset_max": [max(x[0] for x in reset), max(x[1] for x in reset)],
        "lookahead_max_by_j": {j: [max(x[0] for x in v), max(x[1] for x in v)] for j, v in la.items() if v},
        "lookahead_nonzero_share": float(np.mean([x[0] > 0 for v in la.values() for x in v])),
        "seconds_per_lookahead": float(np.median(t_la)),
        "restore_by_decision": restore,
        "lookahead_j0_by_decision": la[0],
    }
    print(json.dumps({k: v for k, v in res.items() if k != "restore_by_decision"}, indent=1), flush=True)
    print("restore (state, frame) by decision:", restore, flush=True)
    print("lookahead j=0 (state, frame) by decision:", la[0], flush=True)
    out = os.path.join(HERE, f"diag_lookahead_{os.environ.get('SLURM_JOB_ID', 'local')}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("DIAG_DONE", out, flush=True)


if __name__ == "__main__":
    main()
