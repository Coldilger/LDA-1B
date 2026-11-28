"""Where does the synced twin first diverge from the main env? (no model)
Decision 0 is run in the main env; then the twin is synced (Twin.sync) and
both envs take the same 12 single control steps in lockstep. After each
step: max |qpos|, |qvel| difference and the actuators whose controls
differ (name, both values)."""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_lookahead as D  # noqa: E402

LA = D.LA


def main():
    cfg = D.SimulationConfig(env_name=D.ENV, n_episodes=1, n_envs=1, video=D.VideoConfig(video_dir=None),
                             multistep=D.MultiStepConfig(n_action_steps=D.STEPS, max_episode_steps=720))
    ms = D._create_single_env(cfg, 0)
    obs0 = D.reset_same(ms)
    act = D.make_actions(ms, obs0)
    twin = LA.Twin(lambda: D._create_single_env(cfg, 0))
    twin.sync(ms)  # resets the twin on the scene
    ms.step(act(0))
    tw = twin.sync(ms)
    (m0, d0), (m1, d1) = LA._md(ms), LA._md(tw)
    s0, s1 = LA.physics_state(ms), LA.physics_state(tw)
    print("after sync: integration state max diff", float(np.max(np.abs(s0 - s1))), flush=True)
    fields = [f for f in ("qacc", "qfrc_actuator", "qfrc_bias", "qfrc_constraint", "actuator_force", "efc_force", "sensordata")]
    for f in fields:
        a, b = getattr(d0, f), getattr(d1, f)
        print(f"  derived {f}: shapes {a.shape} {b.shape}", (float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else "-"), flush=True)
    print("  ncon", d0.ncon, d1.ncon, "nefc", d0.nefc, d1.nefc, flush=True)
    a = act(1)
    for s in range(D.STEPS):
        single = {k: v[s] for k, v in a.items()}
        ms.env.step(dict(single))
        tw.env.step(dict(single))
        dq = float(np.max(np.abs(d0.qpos - d1.qpos)))
        dv = float(np.max(np.abs(d0.qvel - d1.qvel)))
        dc = np.abs(d0.ctrl - d1.ctrl)
        bad = np.flatnonzero(dc > 0)
        names = [(mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, int(i)), float(d0.ctrl[i]), float(d1.ctrl[i]))
                 for i in bad[:8]]
        print(f"step {s}: qpos {dq:.3g} qvel {dv:.3g} ctrl differs at {len(bad)} actuators {names}", flush=True)
    print("FIRSTSTEP_DONE", flush=True)


if __name__ == "__main__":
    main()
