#!/usr/bin/env python3
"""Client for Experiments 6-7 (LDA-1B, RoboCasa): the authors' client
(examples/Robocasa_tabletop/eval_files/simulation_env.py, unmodified) with
one method wrapped, SimulationInferenceEnv._get_actions_from_model:

* every request carries `swap={"role": ...}` for server_policy_swap.py;
* the vector env's autoreset call on a terminal observation (gymnasium 1.x
  steps a terminated env by resetting it and ignoring the action) is sent
  as role "skip", so the server counts only real decisions;
* for the lookahead conditions (SWAP own:+d, real:+h) the future is
  simulated before each decision (lookahead.py): a second environment on
  the same scene is put into the main environment's current state, the
  normal policy (role "lookahead", the control's seeds for that decision)
  drives it single step by single step, the frame h steps ahead is captured
  (resized exactly as the current frame), and the real decision is
  requested with that frame attached. The main environment is never
  touched (exactness of the twin: diag_lookahead.py).

Same launcher fixes as ../launcher/run_client.py (PureOverwatch.log,
seeded scenes); the client is started with tyro on the imported module, not
via runpy, so that the wrapped method is the one that runs.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "launcher"))
sys.path.insert(0, HERE)

from lda.training.trainer_utils.overwatch import PureOverwatch  # noqa: E402

if not hasattr(PureOverwatch, "log"):
    PureOverwatch.log = lambda self, msg, *args, **kwargs: self.info(msg)

import seeded_episodes  # noqa: E402

seeded_episodes.install()

import dataclasses  # noqa: E402

import tyro  # noqa: E402

import lookahead as LA  # noqa: E402
from examples.Robocasa_tabletop.eval_files import simulation_env as SE  # noqa: E402

SWAP = os.environ["SWAP"]
OWN_D = int(SWAP[5:]) if SWAP.startswith("own:+") else 0
REAL_H = int(SWAP[6:]) if SWAP.startswith("real:+") else 0
STEPS = 12

CTX = {"swap": {"role": "main"}}
_orig_get = SE.SimulationInferenceEnv._get_actions_from_model
_orig_setup = SE.SimulationInferenceEnv.setup_environment
TWIN = {}


def _setup(self, config):
    if OWN_D or REAL_H:  # same settings as the main env, no video
        cfg = dataclasses.replace(config, video=SE.VideoConfig(video_dir=None))
        TWIN["twin"] = LA.Twin(lambda: SE._create_single_env(cfg, 0))
    return _orig_setup(self, config)


def _video(obs):
    return [k for k in obs if k.startswith("video")][0]


def _batch(obs):
    """Single-env observation -> the layout SyncVectorEnv hands the client."""
    return {k: (v,) if isinstance(v, str) else np.asarray(v)[None] for k, v in obs.items()}


def _install_tag(policy):
    client = policy.client
    if getattr(client, "_swap_tagged", False):
        return
    orig = client.predict_action
    client.predict_action = lambda q: orig({**q, "swap": CTX["swap"]})
    client._swap_tagged = True


def _get_actions(self, observations):
    _install_tag(self.model)
    venv = self.env
    if bool(np.asarray(getattr(venv, "_autoreset_envs", [False]))[0]):
        CTX["swap"] = {"role": "skip"}
        return _orig_get(self, observations)
    future, steps = {}, 0
    if OWN_D or REAL_H:
        twin = TWIN["twin"].sync(venv.envs[0])
        guard = LA.RngGuard()
        guard.__enter__()
        o, j = observations, 0
        while True:
            CTX["swap"] = {"role": "lookahead", "j": j}
            acts = _orig_get(self, o)
            if OWN_D and j == OWN_D:
                break
            n = STEPS if OWN_D else min(STEPS, REAL_H - steps)
            ended = False
            for s in range(n):
                ob, _, term, trunc, _ = twin.step({k: np.asarray(v)[0, s:s + 1] for k, v in acts.items()})
                steps += 1
                if REAL_H and steps == REAL_H:
                    future[str(REAL_H)] = self.model._resize_image(np.asarray(ob[_video(ob)])[-1])
                if term or trunc:
                    ended = True
                    break
            if ended or (REAL_H and steps >= REAL_H):
                if REAL_H and str(REAL_H) not in future:
                    future["last"] = self.model._resize_image(np.asarray(ob[_video(ob)])[-1])
                break
            o, j = _batch(ob), j + 1
        guard.__exit__()
    CTX["swap"] = {"role": "main", "future": future, "steps": steps}
    return _orig_get(self, observations)


SE.SimulationInferenceEnv._get_actions_from_model = _get_actions
SE.SimulationInferenceEnv.setup_environment = _setup

if os.environ.get("DISPLACE_STEP"):  # Experiment 10: cup displacement (no-op unless set)
    sys.path.insert(0, os.path.join(HERE, "..", "experiment10_displace"))
    import displace_rc  # noqa: E402

    print("[exp10] displacement step=%d dist=%.3f" % displace_rc.install(SE), flush=True)

if __name__ == "__main__":
    tyro.cli(SE.eval_gr1_unified)
