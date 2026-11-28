"""Which Python-side state differs between the main env and the twin after
Twin.sync? (lookahead.py; no model.) After one lookahead the twin is synced
again and both robosuite env object graphs are walked in parallel; every
numeric leaf (array / scalar) that differs is printed with its path."""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_lookahead as D  # noqa: E402  (sets up paths, seeding, env factory)

LA = D.LA


def walk(a, b, path, out, seen, depth=0):
    if id(a) in seen or depth > 12:
        return
    seen.add(id(a))
    if isinstance(a, (np.ndarray, np.generic, int, float, bool)) and not isinstance(a, type):
        try:
            if np.shape(a) != np.shape(b) or not np.array_equal(np.asarray(a), np.asarray(b)):
                diff = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) if np.shape(a) == np.shape(b) else -1
                out.append((path, np.shape(a), diff))
        except Exception:
            pass
        return
    mod = getattr(type(a), "__module__", "") or ""
    if mod.startswith(("mujoco", "robosuite.utils.binding_utils", "OpenGL")):
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                walk(a[k], b[k], f"{path}[{k!r}]", out, seen, depth + 1)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(a, "__dict__") and hasattr(b, "__dict__") and not callable(a):
        for k, v in vars(a).items():
            if k in vars(b):
                walk(v, vars(b)[k], f"{path}.{k}", out, seen, depth + 1)


def main():
    cfg = D.SimulationConfig(env_name=D.ENV, n_episodes=1, n_envs=1, video=D.VideoConfig(video_dir=None),
                             multistep=D.MultiStepConfig(n_action_steps=D.STEPS, max_episode_steps=720))
    ms = D._create_single_env(cfg, 0)
    obs0 = D.reset_same(ms)
    act = D.make_actions(ms, obs0)
    twin = LA.Twin(lambda: D._create_single_env(cfg, 0))
    for k in range(3):
        tw = twin.sync(ms)
        if k > 0:
            out = []
            walk(LA.robosuite_env(ms), LA.robosuite_env(tw), "env", out, set())
            print(f"decision {k}: {len(out)} differing leaves after sync", flush=True)
            for p, sh, d in sorted(out, key=lambda x: -x[2])[:80]:
                print(f"  {p} {sh} {d:.3g}", flush=True)
        with LA.RngGuard():
            for j in range(3):
                a = act(k + j)
                for s in range(D.STEPS):
                    tw.step({key: v[s:s + 1] for key, v in a.items()})
        ms.step(act(k))
    print("PYSTATE_DONE", flush=True)


if __name__ == "__main__":
    main()
