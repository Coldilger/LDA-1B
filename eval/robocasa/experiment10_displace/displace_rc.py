"""Experiment 10 (advisor's point 8), LDA-1B on RoboCasa: unexpected
displacement of the cup mid-episode. Same design as F1-VLA's
eval/bridge/experiment10_displace/displace.py (mid-episode displacement as
in Diffusion Policy, Chi et al., 2023), adapted to robosuite/MuJoCo.

install() wraps the client's SE._create_single_env: the GrootRoboCasaEnv
(gym level, below the video and multi-step wrappers) gets a step counter.
After low-level step T_D (DISPLACE_STEP) the task object ("obj", the cup) is
moved by D metres (DISPLACE_DIST) in the horizontal plane, perpendicular to
the line from the robot's base to the object (to the robot's left on even
episodes, right on odd: same for every condition, so episodes stay paired).
Height and orientation are kept, velocities zeroed, the physics forwarded,
and the observation of that step rebuilt, so the multi-step wrapper (and the
next decision) sees the moved cup. Not moved if the robot is already
touching/holding it (robosuite's check_grasp on the object), recorded.
DISPLACE_DIST=0 keeps the bookkeeping without moving anything.

Per episode a JSON line to DISPLACE_LOG: scene seed (if known), whether
displaced, grasped before T_D, the object's old and new xy, and the
end-effector positions per step (world frame).
"""

from __future__ import annotations

import json
import os

import numpy as np

STATE = {"episode": -1}


def _rs(u):
    return u.env  # GrootRoboCasaEnv -> robosuite env


def _obj(rs):
    return rs.objects["obj"]


def _eef(rs):
    r = rs.robots[0]
    out = []
    for arm in getattr(r, "arms", ["right"]):
        try:
            out.append([float(x) for x in rs.sim.data.site_xpos[r.eef_site_id[arm]]])
        except Exception:  # noqa: BLE001
            pass
    return out


def _grasped(rs):
    r, obj = rs.robots[0], _obj(rs)
    for arm in getattr(r, "arms", ["right"]):
        try:
            if rs._check_grasp(gripper=r.gripper[arm], object_geoms=obj):
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def displace_now(u, dist: float, sign: float, rec: dict):
    rs = _rs(u)
    joint = _obj(rs).joints[0]
    qpos = np.array(rs.sim.data.get_joint_qpos(joint), dtype=np.float64)
    base = np.array(rs.sim.data.get_body_xpos(rs.robots[0].robot_model.root_body), dtype=np.float64)
    d = qpos[:2] - base[:2]
    perp = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    new = qpos.copy()
    new[:2] += sign * dist * perp
    grasped = _grasped(rs)
    rec.update(old_xy=qpos[:2].tolist(), base_xy=base[:2].tolist(), grasped_before=grasped,
               new_xy=(qpos[:2] if grasped else new[:2]).tolist())
    if grasped or dist == 0:
        return None
    rs.sim.data.set_joint_qpos(joint, new)
    rs.sim.data.set_joint_qvel(joint, np.zeros(6))
    rs.sim.forward()
    rec["displaced"] = True
    raw = rs._get_observations(force_update=True)
    return u.get_groot_observation(u.get_basic_observation(raw))


def install(SE, step_at: int | None = None, dist: float | None = None, log: str | None = None):
    step_at = int(os.environ.get("DISPLACE_STEP", "24") if step_at is None else step_at)
    dist = float(os.environ.get("DISPLACE_DIST", "0.05") if dist is None else dist)
    log = log or os.environ["DISPLACE_LOG"]
    orig_create = SE._create_single_env

    def flush(u):
        rec = getattr(u, "_e10_rec", None)
        if rec is not None:
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            u._e10_rec = None

    def create(config, idx):
        env = orig_create(config, idx)
        u = env.unwrapped
        orig_reset, orig_step = u.reset, u.step

        def reset(seed=None, options=None):
            flush(u)
            obs, info = orig_reset(seed=seed, options=options)
            STATE["episode"] += 1
            u._e10_n = 0
            k = getattr(u, "_seeded_episode_k", None)  # seeded_episodes: scene seed = BASE + k - 1
            base = os.environ.get("EPISODE_SEED_BASE")
            if seed is None and k is not None and base is not None:
                seed = int(base) + k - 1
            u._e10_rec = dict(seed=seed, episode=STATE["episode"], step_at=step_at, dist=dist,
                              displaced=False, grasped_before=False, eef=[_eef(_rs(u))])
            return obs, info

        def step(action):
            obs, rew, term, trunc, info = orig_step(action)
            u._e10_n += 1
            rec = u._e10_rec
            if rec is not None:
                if u._e10_n == step_at:
                    sign = 1.0 if (rec["seed"] if rec["seed"] is not None else rec["episode"]) % 2 == 0 else -1.0
                    new = displace_now(u, dist, sign, rec)
                    if new is not None:
                        obs = new
                rec["eef"].append(_eef(_rs(u)))
                # first step at which the hand grasps the cup (pilot: when to displace)
                if rec.get("first_grasp_step") is None and _grasped(_rs(u)):
                    rec["first_grasp_step"] = u._e10_n
                if info.get("success"):
                    rec["success_step"] = rec.get("success_step") or u._e10_n
            return obs, rew, term, trunc, info

        u.reset, u.step = reset, step
        u._e10_rec = None
        u._e10_flush = lambda: flush(u)
        return env

    SE._create_single_env = create
    return step_at, dist
