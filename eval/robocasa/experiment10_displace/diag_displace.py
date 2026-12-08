"""Check of displace_rc.py (Experiment 10, LDA-1B), no model.

Scene seed SEED, the cup task, the multi-step client chain with the
displacement hook installed (DISPLACE_STEP=24, DISPLACE_DIST=0.05).
Actions: hold the initial pose (each part's current state), so nothing but
the hook moves the cup. Checks:
  * after step 24 the cup's xy moved by DISPLACE_DIST, sideways from the
    robot's base, height unchanged;
  * the decision-boundary frame after the displacement differs from the
    same frame of an undisplaced run (DISPLACE_DIST=0), and the frames
    before it are identical (the hook changes nothing earlier);
  * the cup stays where it was put over the next 4 decisions (settling).
Writes one-line JSON results.
"""

from __future__ import annotations

import json
import os
import sys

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
from examples.Robocasa_tabletop.eval_files import simulation_env as SE  # noqa: E402

import displace_rc  # noqa: E402

ENV = "gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env"
STEPS, N_DEC, T_D = 12, 6, 24


def frame_of(obs):
    k = [k for k in obs if k.startswith("video")][0]
    return np.asarray(obs[k])[-1]


def hold_actions(ms, obs0):
    acts = {}
    for key in ms.action_space.spaces:
        skey = "state." + key.split(".", 1)[1]
        sp = ms.action_space[key]
        base = np.asarray(obs0[skey])[-1] if skey in obs0 else (sp.low[0] + sp.high[0]) / 2
        acts[key] = np.repeat(base[None].astype(sp.dtype), STEPS, axis=0)
    return acts


def run(dist):
    SE._create_single_env = ORIG
    log = os.path.join(os.environ["OUT"], f"diag_d{dist}.jsonl")
    displace_rc.install(SE, step_at=T_D, dist=dist, log=log)
    cfg = SE.SimulationConfig(env_name=ENV, n_episodes=1, n_envs=1, video=SE.VideoConfig(video_dir=None),
                              multistep=SE.MultiStepConfig(n_action_steps=STEPS, max_episode_steps=720))
    ms = SE._create_single_env(cfg, 0)
    ms.unwrapped._seeded_episode_k = 0
    obs, _ = ms.reset()
    acts = hold_actions(ms, obs)
    rs = ms.unwrapped.env
    joint = rs.objects["obj"].joints[0]
    frames, cup = [frame_of(obs)], [np.array(rs.sim.data.get_joint_qpos(joint)[:3])]
    for _ in range(N_DEC):
        obs, *_ = ms.step({k: v.copy() for k, v in acts.items()})
        frames.append(frame_of(obs))
        cup.append(np.array(rs.sim.data.get_joint_qpos(joint)[:3]))
    rec = dict(ms.unwrapped._e10_rec)
    rec.pop("eef", None)
    ms.unwrapped._e10_flush()
    ms.close()
    return frames, np.array(cup), rec


ORIG = SE._create_single_env
f0, c0, r0 = run(0.0)
f1, c1, r1 = run(0.05)
kd = T_D // STEPS  # decision boundary right after the displacement
res = dict(
    rec_undisplaced=r0, rec_displaced=r1,
    frames_identical_before=[bool(np.array_equal(f0[i], f1[i])) for i in range(kd)],
    frame_diff_after=[float(np.abs(f0[i].astype(float) - f1[i].astype(float)).mean()) for i in range(kd, N_DEC + 1)],
    cup_xy_shift_at_decisions=[float(np.linalg.norm(c1[i, :2] - c0[i, :2])) for i in range(N_DEC + 1)],
    cup_z_change=[float(c1[i, 2] - c0[i, 2]) for i in range(N_DEC + 1)],
    cup_drift_after=float(np.linalg.norm(c1[-1, :2] - c1[kd, :2])),
)
print("DIAG_RESULT " + json.dumps(res), flush=True)
