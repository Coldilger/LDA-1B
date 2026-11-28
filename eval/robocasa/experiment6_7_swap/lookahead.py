"""Simulated future for the closed loop (Experiments 6-7, LDA-1B, RoboCasa).

In the closed loop the future does not exist yet, so it is simulated, as in
F1-VLA's eval/bridge/experiment6_7_swap (EnvTap): a second, independent
environment (`Twin`) is kept on the main episode's scene and, before every
lookahead, put into the main environment's current state; the normal
policy then drives it forward. The main environment is never touched.

* Scene: the twin is reset with the main episode's scene seed
  (seeded_episodes: same seed -> same layout, objects and placements;
  diag_lookahead.py found two resets with one seed bit-identical).
* State: MuJoCo's full integration state (mj_getState / mj_setState with
  mjSTATE_INTEGRATION: time, positions, velocities, activations, controls,
  warm start, applied forces, mocap, equality flags -- what MuJoCo documents
  as needed to reproduce mj_step exactly) is copied from the main sim to the
  twin's (without mj_forward, see sync); then every numeric leaf of the robosuite
  env's Python object graph (`transplant`: controller goals and torques,
  robot buffers, observable caches, step counters; diag_pystate.py lists
  what differs without it), and the MultiStepWrapper's observation history.
* Python's and numpy's global RNG states are saved and restored around all
  twin work (the twin's reset reseeds them).

An earlier version deep-copied the environment chain with the physics
shared and restored the state afterwards; diag_lookahead.py (job 797325)
showed that this disturbed the main episode from the second decision on
and predicted a wrong future (robosuite keeps numpy views into the sim
data and sensor closures bound to the original env, which a deep copy
breaks). Exactness of the twin is checked by diag_lookahead.py.
"""

from __future__ import annotations

import copy
import random

import mujoco
import numpy as np

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def robosuite_env(ms_env):
    """The robosuite environment at the bottom of the client's chain."""
    e = ms_env
    while not hasattr(e, "sim"):
        e = e.env
    return e


def _find(env, attr: str):
    """The wrapper in the chain that holds `attr` (e.g. the video wrapper)."""
    e = env
    while e is not None:
        if attr in vars(e):
            return e
        e = getattr(e, "env", None)
    return None


def _md(ms_env):
    sim = robosuite_env(ms_env).sim
    return sim.model._model, sim.data._data


def physics_state(ms_env) -> np.ndarray:
    m, d = _md(ms_env)
    s = np.empty(mujoco.mj_stateSize(m, SPEC))
    mujoco.mj_getState(m, d, s, SPEC)
    return s


_SKIP_MODULES = ("mujoco", "robosuite.utils.binding_utils", "robosuite.renderers", "OpenGL")


def _leaf(x):
    return isinstance(x, (np.ndarray, np.generic, int, float, bool, str, type(None)))


def _copy_leaf(src, dst):
    if isinstance(src, np.ndarray) and isinstance(dst, np.ndarray) and src.shape == dst.shape \
            and src.dtype == dst.dtype and dst.flags.writeable:
        dst[...] = src  # in place: dst may be a view other objects hold
        return dst
    return copy.copy(src)


def transplant(src, dst, seen=None, depth=0):
    """Copy every numeric / plain leaf of `src`'s object graph into the
    structurally identical `dst` (robosuite env of the twin): controller
    goals and torques, robot buffers, observable caches, step counters.
    MuJoCo / render objects are skipped (their state is copied with
    mj_setState); callables are left alone. Returns the number of leaves."""
    seen = set() if seen is None else seen
    if id(dst) in seen or depth > 14:
        return 0
    seen.add(id(dst))
    n = 0
    if isinstance(src, dict) and isinstance(dst, dict):
        items = [(k, src[k]) for k in src if k in dst]
        for k, v in items:
            if _leaf(v):
                dst[k] = _copy_leaf(v, dst[k]); n += 1
            else:
                n += transplant(v, dst[k], seen, depth + 1)
    elif isinstance(src, list) and isinstance(dst, list):
        if len(src) != len(dst):
            dst[:] = copy.deepcopy(src); return 1
        for i, v in enumerate(src):
            if _leaf(v):
                dst[i] = _copy_leaf(v, dst[i]); n += 1
            else:
                n += transplant(v, dst[i], seen, depth + 1)
    elif isinstance(src, tuple) and isinstance(dst, tuple) and len(src) == len(dst):
        for v, w in zip(src, dst):
            if not _leaf(v):
                n += transplant(v, w, seen, depth + 1)
    elif hasattr(src, "__dict__") and hasattr(dst, "__dict__") and not callable(src) \
            and not (getattr(type(src), "__module__", "") or "").startswith(_SKIP_MODULES):
        dv = vars(dst)
        for k, v in list(vars(src).items()):
            if k not in dv or k == "sim" or callable(v):
                continue
            if _leaf(v):
                setattr(dst, k, _copy_leaf(v, dv[k])); n += 1
            elif not (getattr(type(v), "__module__", "") or "").startswith(_SKIP_MODULES):
                n += transplant(v, dv[k], seen, depth + 1)
    return n


class RngGuard:
    def __enter__(self):
        self.py, self.np = random.getstate(), np.random.get_state()

    def __exit__(self, *exc):
        random.setstate(self.py)
        np.random.set_state(self.np)


class Twin:
    """Independent copy of the main environment for lookahead."""

    def __init__(self, make_env):
        self.make_env = make_env  # () -> MultiStepWrapper chain without video
        self.ms = None
        self.scene_k = None

    def sync(self, main_ms):
        """Put the twin into the main environment's current state; returns it
        with n_action_steps = 1 (single control steps)."""
        main_ce = main_ms.unwrapped
        k = main_ce._seeded_episode_k  # resets done so far; the current scene is k - 1
        with RngGuard():
            if self.ms is None:
                self.ms = self.make_env()
            if self.scene_k != k:
                ce = self.ms.unwrapped
                ce._seeded_episode_k = k - 1
                ce._seeded_no_log = True  # the twin's resets are not episodes
                self.ms.reset()
                self.scene_k = k
            (m0, d0), (m1, d1) = _md(main_ms), _md(self.ms)
            assert (m0.nq, m0.nv, m0.nu, m0.nbody) == (m1.nq, m1.nv, m1.nu, m1.nbody), "twin scene differs"
            s = np.empty(mujoco.mj_stateSize(m0, SPEC))
            mujoco.mj_getState(m0, d0, s, SPEC)
            mujoco.mj_setState(m1, d1, s, SPEC)
            # no mj_forward here: it re-solves the contacts and overwrites the
            # warm start (diag_firststep.py, job 797377: integration state off by
            # 8.7 after it, controls off by 1e-12, positions by 1e-4 after 5 steps);
            # robosuite's step calls forward itself, in both envs alike
        r0, r1 = robosuite_env(main_ms), robosuite_env(self.ms)
        self.n_leaves = transplant(r0, r1)
        self.ms.unwrapped._seeded_success = getattr(main_ce, "_seeded_success", False)
        self.ms.obs = copy.deepcopy(main_ms.obs)
        self.ms.reward = list(main_ms.reward)
        self.ms.done = list(main_ms.done)
        self.ms.info = copy.deepcopy(main_ms.info)
        self.ms.n_action_steps = 1
        return self.ms
